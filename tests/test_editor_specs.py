'''The block catalogue must keep up with the keys the interpreter accepts, and extensions describe their own blocks.'''

import json
import re

import pytest

from generative_redfoot.cli import make_dispatcher
from generative_redfoot.editor import specs
from generative_redfoot.extension_api import PDLBlock
from generative_redfoot.extensions.mlx import MLXModelEvaluation
from generative_redfoot.object_pdl_model import COMMON_KEYS
from tests.test_examples import load_plugin


def catalog_with(*classes):
    dispatcher = make_dispatcher()
    for klass in classes:
        if klass not in dispatcher.DISPATCH_RESOLUTION_ORDER:
            dispatcher.register(klass)
    return specs.catalog(dispatcher)


def place_for(spec):
    return {key.name for key in specs.all_keys(spec)} | set(spec.modes)


@pytest.mark.parametrize('klass', [*make_dispatcher().DISPATCH_RESOLUTION_ORDER, load_plugin().SelfCritiqueModel])
def test_every_declared_key_has_a_place_on_its_block(klass):
    spec = catalog_with(klass).by_class[klass]
    declared = set(klass.KEYS) | set(klass.TRIGGER_KEYS)
    assert declared <= place_for(spec)


def test_definitions_cover_the_toolbox():
    blocks = catalog_with(load_plugin().SelfCritiqueModel)
    definitions = specs.block_definitions(blocks)
    types = [definition['type'] for definition in definitions]
    assert len(types) == len(set(types))
    offered = {item['type'] for category in specs.toolbox(blocks)['contents'] for item in category['contents']}
    assert offered <= set(types)
    assert not offered & {specs.PROGRAM_TYPE, specs.PLACEHOLDER_TYPE, specs.PLACEHOLDER_VALUE_TYPE}
    json.dumps([definitions, specs.toolbox(blocks)])


def test_definition_rows_are_numbered_consistently():
    for definition in specs.block_definitions(specs.catalog(make_dispatcher())):
        rows = [name for name in definition if name.startswith('args')]
        assert all(f'message{name.removeprefix("args")}' in definition for name in rows)


def test_optional_and_row_inputs_exist_on_their_blocks():
    blocks = catalog_with(load_plugin().SelfCritiqueModel)
    definitions = {definition['type']: definition for definition in specs.block_definitions(blocks)}

    def inputs(block_type):
        arguments = [a for name, args in definitions[block_type].items() if name.startswith('args') for a in args]
        return {argument['name'] for argument in arguments if argument['type'].startswith('input')}

    for block_type, names in specs.optional_inputs(blocks).items():
        assert set(names) <= inputs(block_type), block_type
    for block_type, keys in specs.row_keys(blocks).items():
        assert {specs.ROW_INPUT + key for key in keys} <= inputs(block_type), block_type
    assert specs.row_keys(blocks)['pdl_repeat'] == ['for', specs.EXTRA_KEY]
    assert 'ROW:model' not in specs.optional_inputs(blocks)['pdl_model']


def test_message_placeholders_match_their_arguments():
    for definition in specs.block_definitions(catalog_with(load_plugin().SelfCritiqueModel)):
        for name, arguments in definition.items():
            if name.startswith('args'):
                message = definition[f'message{name.removeprefix("args")}']
                assert len(re.findall(r'(?<!%)%\d', message)) == len(arguments), (definition['type'], message)


def test_the_diagram_has_no_yaml_text_areas():
    '''Multiline fields hold strings (literals, descriptions, messages), never YAML documents'''
    blocks = catalog_with(load_plugin().SelfCritiqueModel)
    text_keys = {key.name for spec in (*blocks.specs, specs.CACHE_BUILD_SPEC, specs.SERVER_SPEC)
                 for key in specs.all_keys(spec) if key.kind == 'text'} | {specs.TEXT_FIELD}
    for definition in specs.block_definitions(blocks):
        for name, arguments in definition.items():
            if name.startswith('args'):
                for argument in arguments:
                    if argument['type'] == 'field_multilinetext':
                        assert argument['name'] in text_keys, (definition['type'], argument['name'])
    assert definitions_named(blocks, specs.VALUE_TYPE)['args1'][0]['type'] == 'field_input'


def definitions_named(blocks, block_type):
    return next(d for d in specs.block_definitions(blocks) if d['type'] == block_type)


def test_extensions_get_their_own_block_from_their_declaration():
    plugin = load_plugin()
    blocks = catalog_with(plugin.SelfCritiqueModel)
    spec = blocks.by_class[plugin.SelfCritiqueModel]
    assert spec.type == 'pdl_ext_critique_model'
    assert spec.title == 'self-critique model'
    assert spec.colour == 290
    assert [key.name for key in spec.keys[:4]] == ['critique_model', 'revisions', 'critique_prompts', 'critique_item']
    by_name = {key.name: key for key in spec.keys}
    assert by_name['critique_model'].label == 'model' and by_name['critique_model'].required
    assert by_name['revisions'].kind == 'yaml' and by_name['revisions'].prominent
    assert {'input', 'parameters', 'alpha_one'} <= set(by_name)  # inherited from the model block
    assert 'model' not in by_name  # renamed by MODEL_KEY
    assert specs.toolbox(blocks)['contents'][-1] == {
        'kind': 'category', 'name': 'Extensions', 'contents': [{'kind': 'block', 'type': 'pdl_ext_critique_model'}]
    }


class Shout(PDLBlock):
    TRIGGER_KEYS = frozenset({'shout'})
    KEYS = frozenset({'shout', 'times', 'loud'})


class Whisper(PDLBlock):
    TRIGGER_KEYS = frozenset({'whisper_text', 'whisper_file'})
    KEYS = frozenset({'whisper_text', 'whisper_file', 'volume'})


class Critic(MLXModelEvaluation):
    MODEL_KEY = 'critic'
    KEYS = frozenset({'strictness'})
    EDITOR = {'title': 'critic', 'keys': {'strictness': {'kind': 'choice', 'choices': ['low', 'high']}}}


class HarshCritic(Critic):
    MODEL_KEY = 'harsh_critic'
    EDITOR = {'colour': 0, 'keys': {'strictness': {'label': 'how harsh', 'prominent': True}}}


class Custom(PDLBlock):
    '''Claims mappings by its own rule, so the editor cannot tell which mappings are its'''

    @classmethod
    def dispatch_check(cls, item, program):
        return None


def test_an_undeclared_extension_gets_a_value_field_per_key():
    spec = catalog_with(Shout).by_class[Shout]
    assert spec.type == 'pdl_ext_shout' and spec.title == 'shout'
    assert [(key.name, key.kind, key.required) for key in spec.keys] == [
        ('shout', 'yaml', True), ('loud', 'yaml', False), ('times', 'yaml', False)
    ]


def test_several_trigger_keys_share_a_mode_menu():
    spec = catalog_with(Whisper).by_class[Whisper]
    assert spec.modes == ('whisper_file', 'whisper_text')
    assert [key.name for key in spec.keys] == ['volume']


def test_a_subclass_refines_its_parents_declaration():
    blocks = catalog_with(Critic, HarshCritic)
    critic, harsh = blocks.by_class[Critic], blocks.by_class[HarshCritic]
    assert (critic.title, critic.colour) == ('critic', 260)
    assert (harsh.title, harsh.colour) == ('critic', 0)
    strictness = {key.name: key for key in harsh.keys}['strictness']
    assert (strictness.kind, strictness.label, strictness.prominent) == ('choice', 'how harsh', True)
    assert strictness.choices == (('low', 'low'), ('high', 'high'))
    assert harsh.keys[0].name == 'strictness' and {key.name for key in harsh.keys} >= {'harsh_critic', 'input'}


def test_classes_without_trigger_keys_are_not_offered():
    assert Custom not in catalog_with(Custom).by_class


def test_labels_cannot_inject_placeholders():
    class Percent(PDLBlock):
        TRIGGER_KEYS = frozenset({'pct'})
        EDITOR = {'title': '100% sure', 'keys': {'pct': {'label': 'rate %1'}}}

    definition = definitions_named(catalog_with(Percent), 'pdl_ext_pct')
    assert definition['message0'] == '100%% sure'
    assert any(value == 'rate %%1 %1 %2' for name, value in definition.items() if name.startswith('message'))


def declaring(editor, keys=frozenset({'go', 'level'})):
    return type('Bad', (PDLBlock,), {'TRIGGER_KEYS': frozenset({'go'}), 'KEYS': keys, 'EDITOR': editor})


@pytest.mark.parametrize(
    ('editor', 'fragment'),
    [
        ('not a mapping', 'expected a mapping'),
        ({'titel': 'x'}, "unknown entry 'titel'"),
        ({'colour': 400}, 'from 0 to 360'),
        ({'colour': True}, 'from 0 to 360'),
        ({'title': ''}, 'non-empty'),
        ({'keys': ['go']}, 'mapping of key names'),
        ({'keys': {'nope': {}}}, 'does not accept this key'),
        ({'keys': {'_go': {}}}, 'reserved'),
        ({'keys': {'role': {}}}, 'common keys'),
        ({'keys': {'level': 'value'}}, 'mapping of settings'),
        ({'keys': {'level': {'kind': 'number'}}}, "unknown kind 'number'"),
        ({'keys': {'level': {'kind': 'choice'}}}, 'non-empty "choices"'),
        ({'keys': {'level': {'kind': 'line', 'choices': ['a']}}}, '"choices" needs kind "choice"'),
        ({'keys': {'level': {'kind': 'choice', 'choices': ['a', 'a']}}}, 'repeated'),
        ({'keys': {'level': {'prominent': 'yes'}}}, "'prominent' must be true or false"),
        ({'keys': {'level': {'colour': 3}}}, "unknown setting 'colour'"),
    ],
)
def test_declaration_mistakes_name_the_class_and_entry(editor, fragment):
    with pytest.raises(specs.EditorDeclarationError) as caught:
        catalog_with(declaring(editor))
    assert 'Bad.EDITOR' in str(caught.value)
    assert fragment in str(caught.value)


def test_every_public_kind_is_accepted():
    keys = {f'k_{kind}': {'kind': kind, **({'choices': ['a']} if kind == 'choice' else {})}
            for kind in specs.PUBLIC_KINDS}
    klass = declaring({'keys': keys}, frozenset({'go', *keys}))
    spec = catalog_with(klass).by_class[klass]
    kinds = {key.name: key.kind for key in spec.keys}
    assert {kinds[name] for name in keys} == set(specs.PUBLIC_KINDS.values())
    assert not set(kinds) & COMMON_KEYS
