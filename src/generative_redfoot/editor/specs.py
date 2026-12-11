'''
Editor descriptions of PDL blocks.

The interpreter's classes declare which keys they accept (`KEYS`, `TRIGGER_KEYS`) but not what each key holds, so this
module adds that: a `BlockSpec` per block class, listing its keys and the `kind` of each one.  The converter
(convert.py) uses the specs to move values between YAML and block fields, and `block_definitions` / `toolbox` turn the
same specs into the JSON that Blockly consumes, so a key is described in exactly one place.

Built-in classes have hand-written specs (`CLASS_SPECS`).  Any other registered class (an extension) gets one derived
by `derive_spec`: it starts from the spec of its nearest built-in ancestor, adds every key the class declares, and then
applies the plain-data `EDITOR` attribute that the class (or its bases) may define:

    EDITOR = {
        'title': 'self-critique model', 'colour': 290, 'tooltip': '...',
        'keys': {'revisions': {'kind': 'value', 'label': 'revisions', 'prominent': True, 'required': False}},
    }

`Catalog` holds the specs for one dispatcher.  The public kinds an `EDITOR` may use, and the internal kinds they map to,
are a contract with extension authors (`PUBLIC_KINDS`).

Internal key kinds:

- `line`, `text`: a literal string, in a single-line or multiline field
- `ref`: a literal string, or the legacy `{ $name }` variable reference
- `yaml`: any value, typed into a one-line field as YAML (numbers, `${ ... }` expressions, flow lists and mappings)
- `rows`: a mapping, edited as one name / value row per entry (values are YAML); anything that is not a non-empty
  mapping, such as a `${ ... }` expression for the whole value, is typed as YAML into the key's own field
- `choice`: one of a fixed set of values, shown as a dropdown
- `blocks`: a string or list of blocks (the value of `text`), shown as a statement stack
- `block`: a single child block (or its string / list shorthand), also a statement stack
- `defs`: a mapping of variable names to values, shown as a stack of `pdl_def` blocks

Every block saves bookkeeping in Blockly's `extraState` (key order, which keys were written empty, the YAML shape of
child stacks, the number of rows), so the browser side must give each block `saveExtraState` / `loadExtraState` hooks
that keep it.  Keys that are neither required nor `prominent` are hidden on a block until they have a value or the
block is expanded (`optional_inputs`).  Keys a block has no field for (a typo, or a value its field cannot hold) are
kept as extra name / value rows (`EXTRA_KEY`), shown only when there are some.
'''

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache

from generative_redfoot.extensions.loom import WorldLoomRead
from generative_redfoot.extensions.mlx import CachePrep, MLXAPSModel, MLXModelEvaluation
from generative_redfoot.limits import Limits
from generative_redfoot.object_pdl_model import (
    COMMON_KEYS,
    PDF_READ_MODES,
    PDFRead,
    PDLModel,
    PDLRead,
    PDLRepeat,
    PDLText,
)

# Connection check strings: which blocks may plug into which inputs
BLOCK_CHECK, DEF_CHECK, CACHE_CHECK, SERVER_CHECK = 'PdlBlock', 'PdlDef', 'PdlCache', 'PdlServer'

PROGRAM_TYPE = 'pdl_program'
LITERAL_TYPE = 'pdl_literal'
DEF_TYPE = 'pdl_def'
VALUE_TYPE = 'pdl_value'  # a number, list or plain mapping where a block or definition may stand
PLACEHOLDER_TYPE = 'pdl_placeholder'  # a mapping no loaded class claims: kept, but not editable in the diagram
PLACEHOLDER_VALUE_TYPE = 'pdl_placeholder_value'  # the same for an unusual `cache` / `server` section
CACHE_INTERNAL_TYPE = 'pdl_cache_internal'
CACHE_FILE_TYPE = 'pdl_cache_file'
CACHE_BUILD_TYPE = 'pdl_cache_build'
SERVER_TYPE = 'pdl_server'
EXTENSION_PREFIX = 'pdl_ext_'  # block types derived for extension classes

# Internal field names start with `_` so they cannot collide with a PDL key
MODE_FIELD, SOURCE_FIELD, FILE_FIELD, LABEL_FIELD = '_mode', '_source', '_file', '_label'
NAME_FIELD, BODY_INPUT, TEXT_FIELD = 'name', 'body', 'value'
EXTRA_KEY = '_extra'  # rows holding the keys a block has no field for

STACK_KINDS = frozenset({'blocks', 'block', 'defs'})
ROW_INPUT = 'ROW:'  # prefix of the input that holds a key's field, so the browser can find and hide it

# The kinds an extension's EDITOR may name, and the internal kind each one becomes
PUBLIC_KINDS = {
    'line': 'line',
    'text': 'text',
    'reference': 'ref',
    'value': 'yaml',
    'boolean': 'choice',
    'choice': 'choice',
    'mapping': 'rows',
    'blocks': 'blocks',
    'block': 'block',
}
EDITOR_ENTRIES = frozenset({'title', 'colour', 'tooltip', 'keys'})
KEY_ENTRIES = frozenset({'kind', 'label', 'prominent', 'required', 'choices'})


class EditorDeclarationError(ValueError):
    '''A block class's `EDITOR` attribute cannot be used; the message names the class and the entry'''


def row_field(key: str, index: int, part: str) -> str:
    '''The field of one `rows` entry; `part` is `k` for its name or `v` for its value'''
    return f'{key}:{index}:{part}'


@dataclass(frozen=True)
class Key:
    '''
    One PDL key as the editor sees it.

    Attributes:
        name: the YAML key, which is also the Blockly field or input name
        kind: how the value is shown and converted (see the module docstring)
        required: write the key even when its field is empty on a newly created block
        empty: the value written for a required key whose field is empty
        choices: for `choice` keys, (field value, PDL value) pairs
        prominent: show an optional key's input even while it is empty
        label: the text beside the input (the key name when empty)
    '''

    name: str
    kind: str = 'line'
    required: bool = False
    empty: object = None
    choices: tuple = ()
    prominent: bool = False
    label: str = ''


@dataclass(frozen=True, eq=False)  # hashed by identity: key defaults may be mutable
class BlockSpec:
    '''
    The Blockly block that stands for one PDL block class.

    Attributes:
        type: the Blockly block type
        title: the label on the block
        keys: the class's own keys (the common keys are added by the converter)
        colour: Blockly hue
        modes: alternative trigger keys chosen by a dropdown, which share one source field (the PDF blocks)
        common: whether the block also accepts the keys every PDL block may carry
        tooltip: text shown when hovering over the block
        source_kind: the kind of the shared source field of a block with modes
    '''

    type: str
    title: str
    keys: tuple = ()
    colour: int = 210
    modes: tuple = ()
    common: bool = True
    tooltip: str = ''
    source_kind: str = 'ref'


ROLE_CHOICES = (('system', 'system'), ('user', 'user'), ('assistant', 'assistant'))
CONTRIBUTE_CHOICES = (
    ('context', ['context']),
    ('result', ['result']),
    ('context, result', ['context', 'result']),
    ('result, context', ['result', 'context']),
    ('nothing', []),
)
BOOL_CHOICES = (('true', True), ('false', False))

# The keys every block may carry (COMMON_KEYS in object_pdl_model), split by where they sit on a block
LEADING_COMMON = (Key('description', 'text'), Key('role', 'choice', choices=ROLE_CHOICES, prominent=True))
TRAILING_COMMON = (
    Key('defs', 'defs'),
    Key('def'),
    Key('contribute', 'choice', choices=CONTRIBUTE_CHOICES),
)
EXTRA = Key(EXTRA_KEY, 'rows', label='other keys')

MODEL_COMMON_KEYS = (
    Key('input', 'block', prominent=True),
    Key('parameters', 'rows', prominent=True),
    Key('alpha_one', 'rows'),
    Key('draft_model'),
    Key('cot_prefix'),
)

TEXT_SPEC = BlockSpec('pdl_text', 'text', (Key('text', 'blocks', required=True),), colour=160)
READ_SPEC = BlockSpec(
    'pdl_read',
    'read',
    (
        Key('read', 'ref', required=True),
        Key('message', 'text', prominent=True),
        Key('multiline', 'choice', choices=BOOL_CHOICES),
    ),
    colour=20,
)
REPEAT_SPEC = BlockSpec(
    'pdl_repeat',
    'repeat',
    (
        Key('repeat', 'block', required=True, empty={'text': []}),
        Key('for', 'rows', prominent=True),
        Key('index'),
        Key('while', 'text'),
        Key('until', 'text', prominent=True),
        Key('maxIterations', 'yaml', prominent=True),
    ),
    colour=120,
)
WORDLOOM_SPEC = BlockSpec(
    'pdl_wordloom',
    'WordLoom prompt',
    (Key('read_from_wordloom', required=True, empty=''), Key('items', required=True, empty='')),
    colour=60,
)
MODEL_SPEC = BlockSpec('pdl_model', 'model', (Key('model', required=True, empty=''), *MODEL_COMMON_KEYS), colour=260)
APS_SPEC = BlockSpec(
    'pdl_aps_model', 'APS model', (Key('APSModel', required=True, empty=''), *MODEL_COMMON_KEYS), colour=290
)
CACHE_PREP_SPEC = BlockSpec(
    'pdl_content_model',
    'build prefix cache',
    (
        Key('content_model', required=True, empty=''),
        Key('name', required=True, empty=''),
        Key('file', required=True, empty=''),
        Key('prefix_marker'),
        Key('kv_bits', 'yaml'),
        Key('kv-bits', 'yaml'),  # deprecated spelling, kept so older files round-trip
        Key('kv_group_size', 'yaml'),
        Key('quantized_kv_start', 'yaml'),
        Key('max_kv_size', 'yaml'),
        *MODEL_COMMON_KEYS,
    ),
    colour=330,
)
PDF_SPEC = BlockSpec('pdl_pdf', 'PDF', modes=tuple(PDF_READ_MODES), colour=40)
LIMIT_KEYS = tuple(limit.name for limit in fields(Limits))  # the `server` keys that limit one request
SERVER_SPEC = BlockSpec(
    SERVER_TYPE,
    'server',
    (
        Key('host', required=True, empty=''),
        Key('port', 'yaml', required=True),
        Key('path', required=True, empty=''),
        Key('request_body_marker', required=True, empty=''),
        Key('content_type'),
        Key('log_level'),
        Key('log_path'),
        *(Key(name, 'yaml') for name in LIMIT_KEYS),  # limits.Limits; optional, each has a default
    ),
    colour=0,
    common=False,
)
CACHE_BUILD_SPEC = BlockSpec(CACHE_BUILD_TYPE, 'cache: build', (Key('text', 'blocks', required=True),), colour=330)
PROGRAM_KEYS = (*LEADING_COMMON, *TRAILING_COMMON, Key('text', 'blocks', required=True))

# Built-in PDL block class -> spec.  Other classes get a spec from `derive_spec`
CLASS_SPECS = {
    PDLText: TEXT_SPEC,
    PDLRead: READ_SPEC,
    PDLRepeat: REPEAT_SPEC,
    WorldLoomRead: WORDLOOM_SPEC,
    PDLModel: MODEL_SPEC,
    MLXModelEvaluation: MODEL_SPEC,
    MLXAPSModel: APS_SPEC,
    CachePrep: CACHE_PREP_SPEC,
    PDFRead: PDF_SPEC,
}


def all_keys(spec: BlockSpec) -> tuple:
    '''The spec's keys in the order a new block writes them, including the common keys when the block takes them'''
    if not spec.common:
        return spec.keys
    return (*LEADING_COMMON, *spec.keys, *TRAILING_COMMON)


def trigger_keys(klass) -> tuple:
    '''A class's trigger keys in a stable order'''
    return tuple(sorted(getattr(klass, 'TRIGGER_KEYS', None) or ()))


def accepted_keys(klass) -> set | None:
    '''The keys a class accepts besides the common ones, as `validate_block_keys` sees them; None when unchecked'''
    declared = [
        base.__dict__[name] for base in klass.__mro__ for name in ('KEYS', 'TRIGGER_KEYS') if name in base.__dict__
    ]
    return set().union(*declared) if declared else None


# Deriving specs for extension classes

def _fail(klass, where: str, problem: str):
    raise EditorDeclarationError(f'{klass.__module__}.{klass.__qualname__}.EDITOR{where}: {problem}')


def _choices(klass, where: str, kind: str, entry: Mapping) -> tuple:
    '''The (label, value) pairs of a `choice` or `boolean` key'''
    if kind == 'boolean':
        if 'choices' in entry:
            _fail(klass, where, 'a boolean key has fixed choices; use kind "choice" to list your own')
        return BOOL_CHOICES
    if kind != 'choice':
        if 'choices' in entry:
            _fail(klass, where, f'"choices" needs kind "choice", not {kind!r}')
        return ()
    values = entry.get('choices')
    if not isinstance(values, (list, tuple)) or not values:
        _fail(klass, where, 'kind "choice" needs a non-empty "choices" list')
    pairs = []
    for value in values:
        if isinstance(value, bool):
            label = 'true' if value else 'false'
        elif isinstance(value, (str, int, float)) and value is not None:
            label = str(value)
        else:
            _fail(klass, where, f'choices must be strings, numbers or booleans, got {value!r}')
        if '\n' in label or any(label == existing for existing, _ in pairs):
            _fail(klass, where, f'choice {value!r} is repeated or not a single line')
        pairs.append((label, value))
    return tuple(pairs)


def _declared_key(klass, name, entry, current: Key | None, accepted: set | None) -> Key:
    '''The Key for one entry of `EDITOR['keys']`, refining what the block already had'''
    where = f"['keys'][{name!r}]"
    if not isinstance(name, str) or not name:
        _fail(klass, "['keys']", f'key names must be non-empty strings, got {name!r}')
    if name.startswith('_'):
        _fail(klass, where, 'names starting with "_" are reserved for the editor')
    if name in COMMON_KEYS:
        _fail(klass, where, 'common keys (description, role, def, defs, contribute) are drawn by the editor itself')
    if accepted is not None and name not in accepted:
        _fail(klass, where, f'{klass.__name__} does not accept this key (it is not in KEYS or TRIGGER_KEYS)')
    if not isinstance(entry, Mapping):
        _fail(klass, where, f'expected a mapping of settings, got {type(entry).__name__}')
    if unknown := sorted(set(entry) - KEY_ENTRIES, key=str):
        _fail(klass, where, f'unknown setting {unknown[0]!r}; expected one of {", ".join(sorted(KEY_ENTRIES))}')
    kind = entry.get('kind')
    if kind is not None and kind not in PUBLIC_KINDS:
        _fail(klass, where, f'unknown kind {kind!r}; expected one of {", ".join(PUBLIC_KINDS)}')
    for setting in ('prominent', 'required'):
        if setting in entry and not isinstance(entry[setting], bool):
            _fail(klass, where, f'{setting!r} must be true or false')
    if 'label' in entry and (not isinstance(entry['label'], str) or '\n' in entry['label']):
        _fail(klass, where, '"label" must be a single-line string')
    key = current or Key(name, 'yaml')
    if kind is not None:
        key = replace(key, kind=PUBLIC_KINDS[kind], choices=_choices(klass, where, kind, entry), empty=None)
    elif 'choices' in entry:
        if key.kind != 'choice':
            _fail(klass, where, '"choices" needs kind "choice"')
        key = replace(key, choices=_choices(klass, where, 'choice', entry))
    if key.kind in ('line', 'text', 'ref') and key.required:
        key = replace(key, empty='')
    return replace(
        key,
        label=entry.get('label', key.label),
        prominent=entry.get('prominent', key.prominent),
        required=entry.get('required', key.required),
    )


def _apply_editor(klass, owner, spec: BlockSpec, accepted: set | None) -> BlockSpec:
    '''`spec` refined by the `EDITOR` attribute defined on `owner` (one class of `klass`'s MRO)'''
    declaration = owner.__dict__['EDITOR']
    if not isinstance(declaration, Mapping):
        _fail(owner, '', f'expected a mapping, got {type(declaration).__name__}')
    if unknown := sorted(set(declaration) - EDITOR_ENTRIES, key=str):
        _fail(owner, '', f'unknown entry {unknown[0]!r}; expected one of {", ".join(sorted(EDITOR_ENTRIES))}')
    changes = {}
    for entry in ('title', 'tooltip'):
        if entry in declaration:
            value = declaration[entry]
            if not isinstance(value, str) or not value.strip() or (entry == 'title' and '\n' in value):
                _fail(owner, f'[{entry!r}]', 'expected a non-empty, single-line string' if entry == 'title'
                      else 'expected a non-empty string')
            changes[entry] = value
    if 'colour' in declaration:
        colour = declaration['colour']
        if isinstance(colour, bool) or not isinstance(colour, int) or not 0 <= colour <= 360:
            _fail(owner, "['colour']", f'expected a whole number from 0 to 360 (a Blockly hue), got {colour!r}')
        changes['colour'] = colour
    listed = declaration.get('keys', {})
    if not isinstance(listed, Mapping):
        _fail(owner, "['keys']", f'expected a mapping of key names, got {type(listed).__name__}')
    if spec.modes and (shared := [name for name in listed if name in spec.modes]):
        _fail(owner, f"['keys'][{shared[0]!r}]", 'the trigger keys of this block share one field and a mode menu')
    current = {key.name: key for key in spec.keys}
    declared = [_declared_key(owner, name, entry, current.get(name), accepted) for name, entry in listed.items()]
    rest = tuple(key for key in spec.keys if key.name not in listed)
    return replace(spec, keys=(*declared, *rest), **changes)


def _type_name(klass, taken: set) -> str:
    '''A Blockly type for an extension class, from its first trigger key (or its name), unused so far'''
    base = EXTENSION_PREFIX + re.sub(r'\W', '_', (trigger_keys(klass) or (klass.__name__,))[0])
    name, number = base, 2
    while name in taken:
        name, number = f'{base}_{number}', number + 1
    return name


def derive_spec(klass, block_type: str | None = None) -> BlockSpec:
    '''
    The spec for a registered class: its own built-in spec, or one derived for an extension.

    An extension starts from its nearest ancestor with a built-in spec (with that ancestor's trigger key renamed to the
    class's own, as a `MODEL_KEY` subclass does), gains every other key it accepts as a `value`, and is then refined by
    the `EDITOR` attributes along its MRO, base first.  Raises EditorDeclarationError for a malformed `EDITOR`.

    Args:
        klass: the block class
        block_type: the Blockly type to use for an extension (default `pdl_ext_<first trigger key>`)
    '''
    declares = any('EDITOR' in base.__dict__ for base in klass.__mro__)
    if klass in CLASS_SPECS and not declares:
        return CLASS_SPECS[klass]
    triggers, accepted = trigger_keys(klass), accepted_keys(klass)
    ancestor = next((base for base in klass.__mro__ if base in CLASS_SPECS), None)
    renamed = set()  # an ancestor's trigger key that this class replaced, which a subclass block does not show
    if ancestor is None:
        spec = BlockSpec('', klass.__name__, colour=210)
    else:
        spec = CLASS_SPECS[ancestor]
        old = trigger_keys(ancestor)
        if spec.modes:
            spec = replace(spec, modes=triggers or spec.modes)
            renamed = set(old) - set(triggers)
        elif len(old) == 1 and len(triggers) == 1 and old != triggers:  # e.g. `model` renamed by MODEL_KEY
            renamed = set(old)
            spec = replace(spec, keys=tuple(replace(k, name=triggers[0]) if k.name == old[0] else k
                                            for k in spec.keys))
        if accepted is not None:  # drop inherited keys the class no longer accepts
            spec = replace(spec, keys=tuple(k for k in spec.keys if k.name in accepted))
    if not spec.modes and len(triggers) > 1 and not any(k.name in triggers for k in spec.keys):
        spec = replace(spec, modes=triggers, source_kind='yaml')
    covered = {key.name for key in spec.keys} | set(spec.modes) | COMMON_KEYS | renamed
    new_triggers = [Key(name, 'yaml', required=True) for name in triggers if name not in covered]
    others = [Key(name, 'yaml') for name in sorted(accepted or ()) if name not in covered and name not in triggers]
    spec = replace(spec, keys=(*new_triggers, *spec.keys, *others))
    if ancestor is None or klass is not ancestor:
        spec = replace(spec, type=block_type or _type_name(klass, set()), title=triggers[0] if triggers else spec.title)
    for owner in reversed(klass.__mro__):
        if 'EDITOR' in owner.__dict__:
            spec = _apply_editor(klass, owner, spec, accepted)
    return spec


@dataclass(frozen=True, eq=False)
class Catalog:
    '''
    The specs for the classes registered on one dispatcher.

    Attributes:
        specs: one spec per distinct block, in dispatch resolution order
        by_class: registered class -> spec
        by_type: Blockly type -> spec
    '''

    specs: tuple = ()
    by_class: dict = field(default_factory=dict)
    by_type: dict = field(default_factory=dict)

    @property
    def extensions(self) -> list:
        '''The specs derived for extension classes'''
        return [spec for spec in self.specs if spec.type.startswith(EXTENSION_PREFIX)]


@lru_cache(maxsize=32)
def _catalog_of(classes: tuple) -> Catalog:
    by_class, by_type = {}, {}
    taken = {spec.type for spec in CLASS_SPECS.values()}
    for klass in classes:
        if klass in CLASS_SPECS and not any('EDITOR' in base.__dict__ for base in klass.__mro__):
            spec = CLASS_SPECS[klass]
        elif not trigger_keys(klass):  # a custom dispatch_check cannot be matched without running it
            continue
        else:
            spec = derive_spec(klass, _type_name(klass, taken))
            taken.add(spec.type)
        by_class[klass] = spec
        by_type.setdefault(spec.type, spec)
    return Catalog(tuple(by_type.values()), by_class, by_type)


def catalog(dispatcher) -> Catalog:
    '''
    The block specs for a dispatcher's registered classes.  Raises EditorDeclarationError for a malformed `EDITOR`.

    Args:
        dispatcher: a ParseDispatcher, whose registered classes decide which PDL blocks are offered
    '''
    return _catalog_of(tuple(dispatcher.DISPATCH_RESOLUTION_ORDER))


# Blockly JSON

def _label(text: str) -> str:
    '''Text for a Blockly message, where `%` starts a placeholder'''
    return text.replace('%', '%%')


def _field(name: str, kind: str, choices: tuple = ()) -> dict:
    '''The Blockly argument (field or statement input) for one key'''
    if kind in STACK_KINDS:
        return {'type': 'input_statement', 'name': name, 'check': DEF_CHECK if kind == 'defs' else BLOCK_CHECK}
    if kind == 'choice':
        options = [['(default)', ''], *([label, label] for label, _ in choices)]
        return {'type': 'field_dropdown', 'name': name, 'options': options}
    if kind == 'text':
        return {'type': 'field_multilinetext', 'name': name, 'text': ''}
    return {'type': 'field_input', 'name': name, 'text': ''}


def _definition(block_type: str, title: str, rows: list, colour: int, tooltip: str = '', **connections) -> dict:
    '''
    A Blockly JSON block definition with a title row followed by one row per (label, argument) pair.

    `connections` are the Blockly connection properties (`previousStatement`, `nextStatement`, `output`).
    '''
    definition = {'type': block_type, 'message0': _label(title), 'colour': colour, **connections}
    if tooltip:
        definition['tooltip'] = tooltip
    for number, (label, argument) in enumerate(rows, start=1):
        arguments = [argument]
        if argument['type'].startswith('field'):  # name the row, so it can be found and hidden
            arguments.append({'type': 'input_dummy', 'name': ROW_INPUT + argument['name']})
        placeholders = (f'%{i}' for i in range(1, len(arguments) + 1))
        definition[f'message{number}'] = ' '.join([_label(label), *placeholders]).strip()
        definition[f'args{number}'] = arguments
    return definition


def _rows(keys) -> list:
    '''(label, argument) rows for keys; the extra rows have a header with no field of its own'''
    return [
        (key.label or key.name,
         {'type': 'input_dummy', 'name': ROW_INPUT + key.name} if key.name == EXTRA_KEY
         else _field(key.name, key.kind, key.choices))
        for key in keys
    ]


def _statement(check: str = BLOCK_CHECK) -> dict:
    return {'previousStatement': check, 'nextStatement': check}


def _spec_definition(spec: BlockSpec) -> dict:
    rows = _rows((*all_keys(spec), EXTRA))
    if spec.modes:
        mode = {'type': 'field_dropdown', 'name': MODE_FIELD, 'options': [[m, m] for m in spec.modes]}
        rows = [*_rows(LEADING_COMMON), ('mode', mode), ('source', _field(SOURCE_FIELD, spec.source_kind)),
                *_rows((*TRAILING_COMMON, EXTRA))]
    return _definition(spec.type, spec.title, rows, spec.colour, spec.tooltip, **_statement())


def _fixed_definitions() -> list:
    '''Definitions for the blocks that do not stand for a dispatcher class'''
    placeholder = [('', {'type': 'field_label_serializable', 'name': LABEL_FIELD, 'text': ''})]
    return [
        _definition(
            PROGRAM_TYPE,
            'PDL program',
            [
                *_rows((*LEADING_COMMON, *TRAILING_COMMON)),
                ('cache', {'type': 'input_value', 'name': 'cache', 'check': CACHE_CHECK}),
                ('server', {'type': 'input_value', 'name': 'server', 'check': SERVER_CHECK}),
                ('text', _field('text', 'blocks')),
                *_rows((EXTRA,)),
            ],
            230,
        ),
        _definition(LITERAL_TYPE, 'string', [('', _field(TEXT_FIELD, 'text'))], 160, **_statement()),
        _definition(
            VALUE_TYPE, 'value', [('', _field(TEXT_FIELD, 'yaml'))], 160,
            'A number, list or mapping, written as one line of YAML', **_statement()
        ),
        _definition(
            DEF_TYPE,
            'define',
            [(NAME_FIELD, _field(NAME_FIELD, 'line')), ('as', _field(BODY_INPUT, 'block'))],
            90,
            **_statement(DEF_CHECK),
        ),
        _definition(
            PLACEHOLDER_TYPE, 'not loaded:', placeholder, 0,
            'No loaded block type claims this block.  It is kept as it is and shown in the YAML panel; start the '
            'editor with --extension to edit it.',
            **_statement(),
        ),
        _definition(
            PLACEHOLDER_VALUE_TYPE, 'unusual:', placeholder, 0,
            'This section has a form the editor cannot show.  It is kept as it is and shown in the YAML panel.',
            output=[CACHE_CHECK, SERVER_CHECK],
        ),
        _definition(CACHE_INTERNAL_TYPE, 'cache: internal (*)', [], 330, output=CACHE_CHECK),
        _definition(CACHE_FILE_TYPE, 'cache: file', [('file', _field(FILE_FIELD, 'line'))], 330, output=CACHE_CHECK),
        _definition(CACHE_BUILD_TYPE, 'cache: build', _rows((*all_keys(CACHE_BUILD_SPEC), EXTRA)), 330,
                    output=CACHE_CHECK),
        _definition(SERVER_TYPE, 'server', _rows((*SERVER_SPEC.keys, EXTRA)), SERVER_SPEC.colour, output=SERVER_CHECK),
    ]


def _input_name(name: str, kind: str) -> str:
    '''The name of the Blockly input that holds a key'''
    return name if kind in STACK_KINDS else ROW_INPUT + name


def _typed_keys(blocks: Catalog) -> list:
    '''(block type, keys) for every block that has PDL keys'''
    def with_modes(spec):
        return (*LEADING_COMMON, *TRAILING_COMMON) if spec.modes else all_keys(spec)

    return [
        (PROGRAM_TYPE, (*PROGRAM_KEYS, EXTRA)),
        (CACHE_BUILD_TYPE, (*all_keys(CACHE_BUILD_SPEC), EXTRA)),
        (SERVER_TYPE, (*SERVER_SPEC.keys, EXTRA)),
        *((spec.type, (*with_modes(spec), EXTRA)) for spec in blocks.specs),
    ]


def optional_inputs(blocks: Catalog) -> dict:
    '''Block type -> names of the inputs the browser may hide while they are empty'''
    return {
        block_type: [_input_name(k.name, k.kind) for k in keys if not (k.required or k.prominent)]
        for block_type, keys in _typed_keys(blocks)
    }


def row_keys(blocks: Catalog) -> dict:
    '''Block type -> the keys of that block that are edited as rows'''
    return {block_type: [k.name for k in keys if k.kind == 'rows'] for block_type, keys in _typed_keys(blocks)}


def block_definitions(blocks: Catalog) -> list[dict]:
    '''Blockly JSON definitions for every block the editor can show with a catalog'''
    return [*_fixed_definitions(), *(_spec_definition(spec) for spec in blocks.specs)]


def toolbox(blocks: Catalog) -> dict:
    '''A Blockly category toolbox matching `block_definitions`.  The root program block is deliberately not in it'''
    def category(name: str, block_types) -> dict:
        return {'kind': 'category', 'name': name, 'contents': [{'kind': 'block', 'type': t} for t in block_types]}

    built_in = [spec.type for spec in blocks.specs if not spec.type.startswith(EXTENSION_PREFIX)]
    contents = [
        category('Text', [LITERAL_TYPE, VALUE_TYPE, DEF_TYPE]),
        category('Blocks', built_in),
        category('Program', [CACHE_INTERNAL_TYPE, CACHE_FILE_TYPE, CACHE_BUILD_TYPE, SERVER_TYPE]),
    ]
    if blocks.extensions:
        contents.append(category('Extensions', [spec.type for spec in blocks.extensions]))
    return {'kind': 'categoryToolbox', 'contents': contents}
