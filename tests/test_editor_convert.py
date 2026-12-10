'''YAML <-> workspace conversion: nothing may be lost, and blocks built in the browser must give sensible PDL.'''

import json
from pathlib import Path

import pytest
import yaml

from generative_redfoot import object_pdl_model
from generative_redfoot.cli import make_dispatcher
from generative_redfoot.editor.convert import (
    ConvertError,
    has_comments,
    workspace_to_program,
    workspace_to_yaml,
    yaml_to_workspace,
)
from tests.editor_helpers import block, literal, workspace

TESTS = Path(__file__).parent
SOURCES = {
    **{name: getattr(object_pdl_model, name) for name in ('PDL', 'PDL2', 'PDL3', 'PDL4', 'PDL5')},
    **{
        str(path.relative_to(TESTS.parent)): path.read_text()
        for path in [*(TESTS.parent / 'examples').rglob('*.pdl'), *(TESTS / 'data' / 'editor').glob('*.pdl')]
    },
}

ODD_VALUES = [
    'text: hello',
    'text: []',
    'text: ""',
    'text: [a]',
    'description:\ntext: [a]',
    'text:\n- read:\n- read: file.txt\n  multiline: false\n  message: "two\\nlines\\n"',
    'text:\n- repeat: again\n  maxIterations: 2\n- repeat: [a, b]\n  maxIterations: "${ n }"\n  index: i',
    'text:\n- repeat:\n    model: m\n  for: {x: [1, 2]}\n- repeat:\n    text: [a]\n  until: ${ done }\n',
    'text:\n- model: m\n  input: just a string\n  parameters: {temperature: 0.5, stop: ["a: b"]}',
    'text:\n- model: m\n  input: {text: [a, b]}\n  contribute: []\n  defs:\n    n: 3\n    s: "3"\n    e:\n'
    '    l: [1, 2]\n    r: {$other}\n    m: {key: value}\n    b: {text: nested}',
    'text:\n- 3\n- [nested]\n- {nobody: claims this}\n- {text: a, typo: b}\n- role: tool\n  text: unusual role',
    'text:\n- read: 7\n- {PDF_filename_txt: a.pdf, PDF_filename_ocr: b.pdf}\n- PDF_filename_txt:',
    'cache: "*"\ntext: [a]',
    'cache: saved.safetensors\ntext: [a]',
    'cache:\ntext: [a]',
    'cache: {odd: shape}\nserver: nonsense\ntext: [a]',
    'server: {host: h, port: "80", path: /x, request_body_marker: m, extra: 1}\ntext: [a]',
    'server: {host: h, port: 1, path: /x, request_body_marker: m, max_tokens: 100, request_timeout_seconds: 2.5}\n'
    'text: [a]',
    'surprise: 1\ntext: {model: m}\ndefs: [not, a, mapping]',
    'description: no text at all',
    '1: numeric key\ntext: [a]',
    'text:\n- when: 2026-12-03\n  text: a date',
]


def round_trip(source, dispatcher=None):
    dispatcher = dispatcher or make_dispatcher()
    state = yaml_to_workspace(source, dispatcher)
    state = json.loads(json.dumps(state))  # the workspace travels to the browser as JSON
    output = workspace_to_yaml(state, dispatcher)
    assert yaml.safe_load(output) == yaml.safe_load(source)
    assert yaml_to_workspace(output, dispatcher) == state  # a second pass changes nothing
    return state, output


def block_types(node):
    if isinstance(node, dict):
        if 'type' in node:
            yield node['type']
        for value in node.values():
            yield from block_types(value)
    elif isinstance(node, list):
        for value in node:
            yield from block_types(value)


@pytest.mark.parametrize('name', SOURCES)
def test_repository_programs_round_trip(name):
    state, _ = round_trip(SOURCES[name])
    placeholders = [t for t in block_types(state) if t.startswith('pdl_placeholder')]
    # Only the programs that need an --extension have a block the editor cannot draw here
    assert len(placeholders) == (1 if name.endswith(('critique.pdl', 'remote-chat.pdl')) else 0)
    assert_no_yaml_in_the_diagram(state)


def fields_of(node):
    if isinstance(node, dict):
        if 'type' in node:
            yield from ((node['type'], name, value) for name, value in node.get('fields', {}).items())
        for value in node.values():
            yield from fields_of(value)
    elif isinstance(node, list):
        for value in node:
            yield from fields_of(value)


# Multiline fields, which hold strings that are part of the program rather than YAML
STRING_FIELDS = {'value', 'description', 'message', 'while', 'until'}


def assert_no_yaml_in_the_diagram(state):
    for block_type, name, value in fields_of(state):
        if '\n' in str(value):
            assert block_type == 'pdl_literal' or name in STRING_FIELDS, (block_type, name, value)


@pytest.mark.parametrize('source', ODD_VALUES)
def test_unusual_values_round_trip(source):
    state, _ = round_trip(source)
    assert_no_yaml_in_the_diagram(state)


def test_key_order_is_kept():
    source = 'server: {port: 1, host: h}\ndescription: d\ntext:\n- contribute: [context]\n  text: a\n  role: system\n'
    _, output = round_trip(source)
    loaded = yaml.safe_load(output)
    assert list(loaded) == ['server', 'description', 'text']
    assert list(loaded['text'][0]) == ['contribute', 'text', 'role']
    assert list(loaded['server']) == ['port', 'host']


def test_multiline_strings_are_written_as_literal_blocks():
    _, output = round_trip('text:\n- "one\\ntwo\\n"\n')
    assert '|' in output


def critique_dispatcher():
    from tests.test_examples import load_plugin  # noqa: PLC0415

    dispatcher = make_dispatcher()
    dispatcher.register(load_plugin().SelfCritiqueModel)
    return dispatcher


def text_blocks(state):
    current, found = state['blocks']['blocks'][0]['inputs']['text']['block'], []
    while current:
        found.append(current)
        current = current.get('next', {}).get('block')
    return found


def test_extension_blocks_are_drawn_from_their_declaration():
    state, _ = round_trip(SOURCES['examples/custom_block/critique.pdl'], critique_dispatcher())
    critique = text_blocks(state)[-1]
    assert critique['type'] == 'pdl_ext_critique_model'
    assert critique['fields']['critique_model'] == 'mlx-community/Llama-3.2-3B-Instruct-4bit'
    assert critique['fields']['revisions'] == '1'
    assert critique['extraState']['rows'] == {'parameters': 2}
    assert 'pdl_placeholder' not in set(block_types(state))


def test_blocks_of_an_extension_that_is_not_loaded_are_kept_as_placeholders():
    source = SOURCES['examples/custom_block/critique.pdl']
    state, output = round_trip(source)
    critique = text_blocks(state)[-1]
    assert critique['type'] == 'pdl_placeholder'
    assert critique['fields'] == {'_label': 'critique_model'}
    assert yaml.safe_load(output) == yaml.safe_load(source)


def test_a_placeholder_is_drawn_once_its_extension_is_loaded():
    state = yaml_to_workspace(SOURCES['examples/custom_block/critique.pdl'], make_dispatcher())
    output = workspace_to_yaml(state, make_dispatcher())
    again = yaml_to_workspace(output, critique_dispatcher())
    assert text_blocks(again)[-1]['type'] == 'pdl_ext_critique_model'


def test_extension_blocks_need_their_extension_to_be_read():
    state = yaml_to_workspace(SOURCES['examples/custom_block/critique.pdl'], critique_dispatcher())
    with pytest.raises(ConvertError, match='extension'):
        workspace_to_program(state, make_dispatcher())


def test_unknown_keys_become_extra_rows():
    state, _ = round_trip('text:\n- model: m\n  modle: x\n  role: tool\n')
    model = text_blocks(state)[0]
    assert model['type'] == 'pdl_model'
    assert model['extraState']['rows']['_extra'] == 2
    assert [model['fields'][f'_extra:{i}:k'] for i in range(2)] == ['modle', 'role']
    assert 'role' not in model['fields']


def test_removing_an_extra_row_removes_the_key():
    state = yaml_to_workspace('text:\n- model: m\n  modle: x\n', make_dispatcher())
    text_blocks(state)[0]['extraState']['rows']['_extra'] = 0
    assert workspace_to_program(state, make_dispatcher()).data == {'text': [{'model': 'm'}]}


def test_an_extra_row_replaces_the_field_of_the_same_key():
    state = yaml_to_workspace('text:\n- read: 7\n', make_dispatcher())
    read = text_blocks(state)[0]
    assert read['type'] == 'pdl_read' and read['fields']['_extra:0:k'] == 'read'
    read['fields']['_extra:0:v'] = 'notes.txt'
    assert workspace_to_program(state, make_dispatcher()).data == {'text': [{'read': 'notes.txt'}]}


def test_values_become_one_line_value_blocks():
    state, _ = round_trip('text:\n- 3\n- [1, {a: b}]\n- {}\n')
    assert [(b['type'], b['fields']['value']) for b in text_blocks(state)] == [
        ('pdl_value', '3'), ('pdl_value', '[1, {a: b}]'), ('pdl_value', '{}')
    ]


def test_new_blocks_write_required_keys_and_omit_empty_ones():
    root = block(
        'pdl_program',
        fields={'description': 'new', 'role': ''},
        text=[block('pdl_read'), block('pdl_model', fields={'model': 'm', 'parameters': '{max_tokens: 5}'}),
              block('pdl_repeat', fields={'maxIterations': '2'}, repeat=[literal('a'), literal('b')])],
    )
    assert workspace_to_program(workspace(root), make_dispatcher()).data == {
        'description': 'new',
        'text': [
            {'read': None},
            {'model': 'm', 'parameters': {'max_tokens': 5}},
            {'repeat': {'text': ['a', 'b']}, 'maxIterations': 2},
        ],
    }


def test_clearing_a_field_removes_the_key():
    state = yaml_to_workspace('text:\n- model: m\n  def: answer\n', make_dispatcher())
    model = state['blocks']['blocks'][0]['inputs']['text']['block']
    model['fields']['def'] = ''
    assert workspace_to_program(state, make_dispatcher()).data == {'text': [{'model': 'm'}]}


def test_switching_pdf_mode_renames_the_key_in_place():
    state = yaml_to_workspace('text:\n- PDF_filename_txt: a.pdf\n  def: doc\n', make_dispatcher())
    pdf = state['blocks']['blocks'][0]['inputs']['text']['block']
    pdf['fields']['_mode'] = 'PDF_filename_ocr'
    item = workspace_to_program(state, make_dispatcher()).data['text'][0]
    assert list(item.items()) == [('PDF_filename_ocr', 'a.pdf'), ('def', 'doc')]


@pytest.mark.parametrize('disabled', [{'enabled': False}, {'disabledReasons': ['ORPHANED_BLOCK']}])
def test_loose_and_disabled_blocks_are_ignored(disabled):
    off = {**literal('off'), **disabled}
    root = block('pdl_program', text=[off])
    off['next'] = {'block': literal('on')}
    assert workspace_to_program(workspace(root, literal('loose')), make_dispatcher()).data == {'text': 'on'}


def test_nodes_map_yaml_paths_to_blocks():
    state = yaml_to_workspace('text:\n- repeat: {text: [a, {model: m}]}\n  maxIterations: 1\n', make_dispatcher())
    paths = {node.path for node in workspace_to_program(state, make_dispatcher()).nodes}
    assert {'text[0]', 'text[0].repeat', 'text[0].repeat.text[1]'} <= paths


@pytest.mark.parametrize('source', ['- a list', 'just text', 'text: [unclosed', 'text: &a [*a]'])
def test_files_that_are_not_programs_are_refused(source):
    with pytest.raises(ConvertError):
        yaml_to_workspace(source, make_dispatcher())


@pytest.mark.parametrize(
    'state',
    [
        {},
        workspace(block('pdl_program', 'one'), block('pdl_program', 'two')),
        workspace({'fields': {}}),
        [],
        workspace(block('pdl_program', text=[block('unknown_type')])),
        workspace(block('pdl_program', defs=[block('pdl_def'), ])),
        workspace(block('pdl_program', defs=[block('pdl_def', 'a', {'name': 'x'}),
                                             block('pdl_def', 'b', {'name': 'x'})])),
        workspace(block('pdl_program', text=[block('pdl_model', fields={'model': 'm', 'parameters': '{'})])),
    ],
)
def test_bad_workspaces_are_refused(state):
    with pytest.raises(ConvertError):
        workspace_to_program(state, make_dispatcher())


def test_conversion_errors_name_the_block():
    root = block('pdl_program', text=[block('pdl_value', 'bad', {'value': 'a: ['})])
    with pytest.raises(ConvertError) as caught:
        workspace_to_program(workspace(root), make_dispatcher())
    assert caught.value.block_id == 'bad'


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        ('text: a  # note', True),
        ('# note\ntext: a', True),
        ('text: a\n# note\n', True),
        ('text: "# not one"', False),
        ('text: |\n  # part of the string\n', False),
        ('text: a#b', False),
    ],
)
def test_comments_are_detected(source, expected):
    assert has_comments(source) is expected


def model_block(state):
    return state['blocks']['blocks'][0]['inputs']['text']['block']


def test_mappings_become_rows():
    state = yaml_to_workspace('text:\n- model: m\n  parameters: {max_tokens: 5, stop: [a], s: "5"}\n', make_dispatcher())
    block = model_block(state)
    assert block['extraState']['rows'] == {'parameters': 3}
    assert block['fields']['parameters:0:k'] == 'max_tokens'
    assert block['fields']['parameters:2:v'] == '"5"'
    assert 'parameters' not in block['fields']


@pytest.mark.parametrize(
    'value', ['${ p }', '{}', '[1, 2]', '{"a\\nb": 1}', '{1: one}', '{" padded ": 1}']
)
def test_values_that_do_not_fit_rows_stay_in_one_field(value):
    state, _ = round_trip(f'text:\n- model: m\n  parameters: {value}\n')
    assert 'rows' not in model_block(state)['extraState']


def new_model(rows):
    fields = {'model': 'm'}
    for index, (name, value) in enumerate(rows):
        fields |= {f'parameters:{index}:k': name, f'parameters:{index}:v': value}
    block_ = block('pdl_model', 'the-model', fields)
    block_['extraState'] = {'rows': {'parameters': len(rows)}}
    return workspace(block('pdl_program', text=[block_]))


@pytest.mark.parametrize(
    ('rows', 'expected'),
    [
        ([('max_tokens', '5'), ('', ''), ('eos_token', '')], {'parameters': {'max_tokens': 5, 'eos_token': None}}),
        ([('', '')], {}),
        ([], {}),
    ],
)
def test_rows_added_in_the_browser(rows, expected):
    assert workspace_to_program(new_model(rows), make_dispatcher()).data == {'text': [{'model': 'm', **expected}]}


@pytest.mark.parametrize('rows', [[('a', '1'), ('a', '2')], [('', '1')], [('a', '[')]])
def test_bad_rows_name_the_block(rows):
    with pytest.raises(ConvertError) as caught:
        workspace_to_program(new_model(rows), make_dispatcher())
    assert caught.value.block_id == 'the-model'


def test_removing_every_row_removes_the_key():
    state = yaml_to_workspace('text:\n- model: m\n  parameters: {max_tokens: 5}\n', make_dispatcher())
    model_block(state)['extraState']['rows']['parameters'] = 0
    assert workspace_to_program(state, make_dispatcher()).data == {'text': [{'model': 'm'}]}


def test_server_limits_are_fields_of_the_server_block():
    '''The `server` section's limit keys get their own fields on the server block, not "other keys" rows'''
    state, _ = round_trip('server: {host: h, port: 1, path: /x, request_body_marker: m, max_pdf_pages: 50}\ntext: [a]')

    def find(node):
        if isinstance(node, dict):
            if node.get('type') == 'pdl_server':
                return node
            node = list(node.values())
        if isinstance(node, list):
            return next((found for item in node if (found := find(item))), None)
        return None

    server = find(state)
    assert server['fields']['max_pdf_pages'] == '50'
    assert server.get('extraState', {}).get('rows', {}).get('_extra', 0) == 0
