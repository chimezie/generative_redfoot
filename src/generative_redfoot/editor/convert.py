'''
Conversion between PDL YAML and Blockly workspace state.

`yaml_to_workspace` turns a PDL file into the JSON that `Blockly.serialization.workspaces.load` accepts;
`workspace_to_program` / `workspace_to_yaml` go the other way from what `workspaces.save` returns.  Both take the
dispatcher, whose registered classes (built-in and extensions) decide which block each mapping becomes.

The conversion must never lose content, and the diagram never shows YAML documents (the editor's YAML panel does):

- a key a block has no field for, or whose value its field cannot hold (a typo, `role: tool`), becomes one of the
  block's extra name / value rows, where validation can still report it and the user can fix or remove it;
- a number, list or plain mapping where a block or definition may stand becomes a one-line `pdl_value` block;
- a mapping no loaded class claims (an extension that was not loaded) becomes a `pdl_placeholder` that names its key;
  its content is kept, as YAML, in the block's extraState and written back unchanged.

YAML comments and quoting style are not preserved; key order is.

Blocks record in `extraState`:

- `order`: the keys as written, so they are written back in that order
- `empty`: keys written with no value (`read:`), mapped to that value, since an empty field alone cannot say so
- `shape`: for child stacks, whether the YAML held a string, a list or a single mapping
- `rows`: for mappings edited as rows, the number of rows (fields `key:0:k`, `key:0:v`, ...); the extra rows are
  the rows of `specs.EXTRA_KEY`
- `yaml`: on a placeholder, the YAML of the value it stands for
- `hidden`: on the program block, top-level keys that are not plain strings (which rows cannot name), as YAML
'''

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import count

import yaml

from generative_redfoot.editor import specs
from generative_redfoot.expressions import LEGACY_REFERENCE_PATTERN
from generative_redfoot.object_pdl_model import COMMON_KEYS, PDLProgram

LEGACY_FIELD_PATTERN = re.compile(r'^\{\s*(\$[^\s{}]+)\s*\}$')  # how `{ $name }` is shown in a field
CONVERSION_ERRORS = (KeyError, TypeError, AttributeError, IndexError)  # what a malformed workspace raises
MAX_VALUES = 50_000  # YAML aliases let a tiny file stand for an enormous program; refuse to expand it


class ConvertError(ValueError):
    '''A file or workspace that cannot be converted; `block_id` names the offending block when there is one'''

    def __init__(self, message: str, block_id: str | None = None):
        super().__init__(message)
        self.block_id = block_id


class _UnrepresentableError(Exception):
    '''Raised while building a block from YAML when a field cannot hold a value; the caller finds another place'''


@dataclass
class Node:
    '''
    Where one PDL block of the converted program came from.

    Attributes:
        path: YAML path in the program, e.g. `text[2].repeat`
        block_id: the id of the workspace block
        value: the YAML value the block produced
        position: `item` (must be a block or string) or `def` (may be any value)
        placeholder: whether the block is a placeholder for a mapping that no loaded class claimed
    '''

    path: str
    block_id: str
    value: object
    position: str = 'item'
    placeholder: bool = False


@dataclass
class Program:
    '''A program read from a workspace: its YAML data, the blocks it came from and the root block's id'''

    data: dict
    nodes: list = field(default_factory=list)
    root_id: str = ''
    section_ids: dict = field(default_factory=dict)  # `cache` / `server` -> block id


class _Dumper(yaml.SafeDumper):
    '''Block-style YAML: multiline strings as `|` literals, and no anchors for repeated objects'''

    def ignore_aliases(self, data):
        return True


def _represent_str(dumper, value: str):
    return dumper.represent_scalar('tag:yaml.org,2002:str', value, style='|' if '\n' in value else None)


_Dumper.add_representer(str, _represent_str)


def dump_yaml(value) -> str:
    '''Serialize a value as readable block-style YAML, keeping mapping order'''
    return yaml.dump(value, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120, default_flow_style=False)


def load_yaml(text: str, block_id: str | None = None):
    '''Parse YAML text, reporting mistakes as ConvertError'''
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConvertError(f'invalid YAML: {exc}', block_id) from exc


def has_comments(text: str) -> bool:
    '''Whether a YAML text has comments, which saving from the editor would drop'''
    end = 0
    try:
        for token in yaml.scan(text):
            if '#' in text[end:token.start_mark.index]:  # the scanner skips comments, so they fall between tokens
                return True
            end = max(end, token.end_mark.index)
    except yaml.YAMLError:
        return False
    return '#' in text[end:]


def _check_size(data):
    '''Refuse a program that is too big once its aliases are followed (which includes one that contains itself)'''
    pending, seen = [data], 0
    while pending:
        value = pending.pop()
        seen += 1
        if seen > MAX_VALUES:
            raise ConvertError('the program is too large to edit (or refers to itself)')
        if isinstance(value, Mapping):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)


def _field_yaml(value) -> str:
    '''One line of YAML for a `yaml` field; a string stays unquoted when it reads back as itself'''
    if isinstance(value, str):
        try:
            if '\n' not in value and value == value.strip() and yaml.safe_load(value) == value:
                return value
        except yaml.YAMLError:
            pass
        return json.dumps(value, ensure_ascii=False)
    text = yaml.safe_dump(value, default_flow_style=True, sort_keys=False, allow_unicode=True, width=1 << 30)
    return text.removesuffix('\n').removesuffix('\n...')


def _is_legacy_reference(value) -> bool:
    if not isinstance(value, Mapping) or len(value) != 1:
        return False
    key, content = next(iter(value.items()))
    return content is None and isinstance(key, str) and LEGACY_REFERENCE_PATTERN.match(key) is not None


def _encode_scalar(key: specs.Key, value) -> str:
    '''The field text for a non-stack value, or _UnrepresentableError'''
    if key.kind in ('yaml', 'rows'):  # a `rows` key reaches here only when its value does not fit rows
        return _field_yaml(value)
    if key.kind == 'choice':
        for label, choice in key.choices:
            if type(value) is type(choice) and value == choice:
                return label
        raise _UnrepresentableError
    if key.kind in ('line', 'ref') and isinstance(value, str) and '\n' in value:
        raise _UnrepresentableError  # a single-line field would lose the line breaks when edited
    if key.kind == 'ref':
        if _is_legacy_reference(value):
            name = next(iter(value)).strip()
            if LEGACY_FIELD_PATTERN.match(f'{{ {name} }}'):
                return f'{{ {name} }}'
        if isinstance(value, str) and not LEGACY_FIELD_PATTERN.match(value):
            return value
        raise _UnrepresentableError
    if isinstance(value, str):
        return value
    raise _UnrepresentableError


def _decode_scalar(key: specs.Key, text: str, block_id: str):
    if key.kind in ('yaml', 'rows'):
        return load_yaml(text, block_id)
    if key.kind == 'choice':
        for label, choice in key.choices:
            if label == text:
                return list(choice) if isinstance(choice, list) else choice
        raise ConvertError(f'{text!r} is not a choice for {key.name}', block_id)
    if key.kind == 'ref' and (match := LEGACY_FIELD_PATTERN.match(text)):
        return {match.group(1): None}
    return text


def _fits_rows(value) -> bool:
    '''Whether a value can be edited as name / value rows: a non-empty mapping with plain one-line names'''
    return isinstance(value, Mapping) and bool(value) and all(_row_name(name) for name in value)


def _row_name(name) -> bool:
    '''Whether a mapping key can be typed into a row's name field and read back as itself'''
    return isinstance(name, str) and bool(name) and name == name.strip() and '\n' not in name


def claimer(dispatcher, item: Mapping):
    '''The registered class whose trigger key the mapping holds, without building the block'''
    for klass in dispatcher.DISPATCH_RESOLUTION_ORDER:
        if set(getattr(klass, 'TRIGGER_KEYS', None) or ()) & item.keys():
            return klass
    return None


def placeholder_name(item) -> str:
    '''The key a placeholder is named after: the first one that is not common to every block'''
    names = [str(name) for name in item] if isinstance(item, Mapping) else []
    return next((name for name in names if name not in COMMON_KEYS), names[0] if names else '')


def _chain(blocks: list) -> dict | None:
    '''Link blocks into a statement stack and return its first block'''
    for block, following in zip(blocks, blocks[1:], strict=False):
        block['next'] = {'block': following}
    return blocks[0] if blocks else None


def _put_rows(name: str, value: Mapping, fields: dict, state: dict):
    '''Write a mapping into a block's rows for `name`'''
    state.setdefault('rows', {})[name] = len(value)
    for index, (entry, content) in enumerate(value.items()):
        fields[specs.row_field(name, index, 'k')] = entry
        fields[specs.row_field(name, index, 'v')] = _field_yaml(content)


class _Builder:
    '''Builds workspace blocks from YAML values, numbering them so equal input gives equal output'''

    def __init__(self, dispatcher):
        self.dispatcher = dispatcher
        self.catalog = specs.catalog(dispatcher)
        self.numbers = count(1)

    def block(self, block_type: str, fields=None, stacks=None, state=None) -> dict:
        '''A serialized block; `stacks` maps input names to lists of child blocks'''
        block = {'type': block_type, 'id': f'pdl{next(self.numbers)}'}
        if fields:
            block['fields'] = fields
        inputs = {name: {'block': _chain(children)} for name, children in (stacks or {}).items() if children}
        if inputs:
            block['inputs'] = inputs
        if state:
            block['extraState'] = state
        return block

    def value(self, value) -> dict:
        '''A one-line value block, for a number, list or plain mapping'''
        return self.block(specs.VALUE_TYPE, {specs.TEXT_FIELD: _field_yaml(value)})

    def placeholder(self, value, block_type: str = specs.PLACEHOLDER_TYPE, label: str = '') -> dict:
        '''A block that keeps a value the diagram cannot show, named after its key'''
        fields = {specs.LABEL_FIELD: label or placeholder_name(value)}
        return self.block(block_type, fields, state={'yaml': dump_yaml(value)})

    def item(self, value) -> dict:
        '''The statement block for one item of a list, or for a single child'''
        if isinstance(value, str):
            return self.block(specs.LITERAL_TYPE, {specs.TEXT_FIELD: value})
        if not isinstance(value, Mapping) or not value or not all(isinstance(key, str) for key in value):
            return self.value(value)
        spec = self.catalog.by_class.get(claimer(self.dispatcher, value))
        if spec is None:
            return self.placeholder(value)
        try:
            return self.spec_block(spec, value)
        except _UnrepresentableError:
            return self.placeholder(value)

    def encode_key(self, key: specs.Key, value, fields: dict, stacks: dict, state: dict):
        '''
        Put one key's value into a block's fields / stacks, recording what is needed to write it back.  Raises
        _UnrepresentableError, having changed nothing, when the key's field cannot hold the value.
        '''
        if value is None or (value == '' and key.kind in ('line', 'text', 'ref')):
            state.setdefault('empty', {})[key.name] = value
        elif key.kind == 'defs':
            if not isinstance(value, Mapping) or not all(isinstance(name, str) for name in value):
                raise _UnrepresentableError
            if not value:
                state.setdefault('empty', {})[key.name] = {}
            stacks[key.name] = [self.definition(name, content) for name, content in value.items()]
        elif key.kind in ('blocks', 'block'):
            if isinstance(value, str):
                shape, children = 'str', [value]
            elif isinstance(value, list):
                shape, children = 'list', value
            elif key.kind == 'block':
                shape, children = 'block', [value]
            else:
                raise _UnrepresentableError
            state.setdefault('shape', {})[key.name] = shape
            stacks[key.name] = [self.item(child) for child in children]
        elif key.kind == 'rows' and _fits_rows(value):
            _put_rows(key.name, value, fields, state)
        else:
            fields[key.name] = _encode_scalar(key, value)

    def keys_into(self, keys, item: Mapping, fields: dict, stacks: dict) -> dict:
        '''
        Encode every key of `item` into a block, returns its extraState.  Keys that are not among `keys`, or whose
        value their field cannot hold, become extra rows; _UnrepresentableError when even a row cannot name them.
        '''
        by_name = {key.name: key for key in keys}
        state, extra = {'order': list(item)}, {}
        for name, value in item.items():
            try:
                if name not in by_name:
                    raise _UnrepresentableError
                self.encode_key(by_name[name], value, fields, stacks, state)
            except _UnrepresentableError:
                extra[name] = value
        if extra:
            if not _fits_rows(extra):
                raise _UnrepresentableError
            _put_rows(specs.EXTRA_KEY, extra, fields, state)
        return state

    def spec_block(self, spec: specs.BlockSpec, item: Mapping) -> dict:
        fields, stacks, keys = {}, {}, specs.all_keys(spec)
        if spec.modes:  # the first mode key written is the source; any other one becomes an extra row
            mode = next(name for name in item if name in spec.modes)
            source = specs.Key(mode, spec.source_kind, required=True)
            keys = (*specs.LEADING_COMMON, source, *specs.TRAILING_COMMON)
        state = self.keys_into(keys, item, fields, stacks)
        if spec.modes:
            fields[specs.MODE_FIELD] = mode
            if mode in fields:
                fields[specs.SOURCE_FIELD] = fields.pop(mode)
        return self.block(spec.type, fields, stacks, state)

    def definition(self, name: str, value) -> dict:
        '''A `pdl_def` block for one entry of `defs`'''
        state, stacks = {}, {}
        if value is None:
            state['empty'] = {specs.BODY_INPUT: None}
        else:
            if isinstance(value, str):
                state['shape'], child = {specs.BODY_INPUT: 'str'}, self.item(value)
            else:  # a definition may hold any value: only a mapping some class claims is a block
                claimed = isinstance(value, Mapping) and claimer(self.dispatcher, value) is not None
                state['shape'], child = {specs.BODY_INPUT: 'block'}, self.item(value) if claimed else self.value(value)
            stacks[specs.BODY_INPUT] = [child]
        return self.block(specs.DEF_TYPE, {specs.NAME_FIELD: name}, stacks, state)

    def section(self, name: str, value) -> dict:
        '''The value block for the top-level `cache` or `server` section'''
        try:
            if name == 'cache':
                if value == PDLProgram.INTERNAL_CACHE_NAME:
                    return self.block(specs.CACHE_INTERNAL_TYPE)
                if isinstance(value, str) and value:
                    return self.block(specs.CACHE_FILE_TYPE, {specs.FILE_FIELD: value})
                if isinstance(value, list) and len(value) == 1 and isinstance(value[0], Mapping) \
                        and isinstance(value[0].get('text'), list) and all(isinstance(k, str) for k in value[0]):
                    return self.spec_block(specs.CACHE_BUILD_SPEC, value[0])
            elif isinstance(value, Mapping) and value and all(isinstance(k, str) for k in value):
                return self.spec_block(specs.SERVER_SPEC, value)
        except _UnrepresentableError:
            pass
        return self.placeholder(value, specs.PLACEHOLDER_VALUE_TYPE, f'{name} section')

    def program(self, data: Mapping) -> dict:
        '''The root block.  Top-level keys that rows cannot name are kept in its extraState'''
        fields, stacks, values, extra, hidden = {}, {}, {}, {}, {}
        state = {'order': [str(name) for name in data]}
        keys = {key.name: key for key in specs.PROGRAM_KEYS}
        root = self.block(specs.PROGRAM_TYPE)  # numbered first
        for name, value in data.items():
            if name in ('cache', 'server'):
                values[name] = {'block': self.section(name, value)}
                continue
            try:
                if name not in keys:
                    raise _UnrepresentableError
                self.encode_key(keys[name], value, fields, stacks, state)
            except _UnrepresentableError:
                (extra if _row_name(name) else hidden)[name] = value
        if extra:
            _put_rows(specs.EXTRA_KEY, extra, fields, state)
        if hidden:
            state['hidden'] = dump_yaml(hidden)
        inputs = {name: {'block': _chain(children)} for name, children in stacks.items() if children}
        root.update({'x': 20, 'y': 20, 'deletable': False, 'extraState': state})
        if fields:
            root['fields'] = fields
        if inputs or values:
            root['inputs'] = {**values, **inputs}
        return root


def data_to_workspace(data, dispatcher) -> dict:
    '''
    Workspace state for an already-parsed PDL program.

    Args:
        data: the program mapping, as `yaml.safe_load` returns it
        dispatcher: the ParseDispatcher whose classes decide which block each mapping becomes
    '''
    if not isinstance(data, Mapping):
        raise ConvertError('a PDL program must be a YAML mapping')
    _check_size(data)
    try:
        root = _Builder(dispatcher).program(data)
    except RecursionError as exc:
        raise ConvertError('the program is nested too deeply (or refers to itself)') from exc
    return {'blocks': {'languageVersion': 0, 'blocks': [root]}}


def yaml_to_workspace(text: str, dispatcher) -> dict:
    '''Workspace state for the text of a PDL file (see `data_to_workspace`)'''
    return data_to_workspace(load_yaml(text), dispatcher)


def _enabled(block: Mapping) -> bool:
    return block.get('enabled', True) and not block.get('disabledReasons')


def _stack(block: Mapping, name: str) -> list:
    '''The enabled blocks of a statement input, in order'''
    current = block.get('inputs', {}).get(name, {}).get('block')
    blocks = []
    while current:
        if _enabled(current):
            blocks.append(current)
        current = current.get('next', {}).get('block')
    return blocks


def _join(path: str, name: str) -> str:
    return f'{path}.{name}' if path else name


def _ordered(values: dict, order: list) -> dict:
    '''`values` with the keys listed in `order` first, in that order, then the rest as they are'''
    names = {str(name): name for name in values}  # `order` holds text, and a mistaken file may have other keys
    return {**{names[name]: values[names[name]] for name in order if name in names}, **values}


def _hidden_yaml(block: Mapping, entry: str):
    '''A YAML value kept in a block's extraState'''
    return load_yaml(str((block.get('extraState') or {}).get(entry, '')), block.get('id', ''))


class _Reader:
    '''Reads YAML values back out of workspace blocks, recording a Node for each block'''

    def __init__(self, dispatcher):
        self.catalog = specs.catalog(dispatcher)
        self.nodes = []

    def item(self, block: Mapping, path: str, position: str = 'item'):
        '''The value of one statement block'''
        block_id, block_type = block.get('id', ''), block['type']
        fields = block.get('fields', {})
        node = Node(path, block_id, None, position)
        self.nodes.append(node)
        if block_type == specs.LITERAL_TYPE:
            node.value = fields.get(specs.TEXT_FIELD, '')
        elif block_type == specs.VALUE_TYPE:
            node.value = load_yaml(fields.get(specs.TEXT_FIELD, ''), block_id)
        elif block_type == specs.PLACEHOLDER_TYPE:
            node.value, node.placeholder = _hidden_yaml(block, 'yaml'), True
        elif spec := self.catalog.by_type.get(block_type):
            node.value = self.spec_block(spec, block, path)
        else:
            raise ConvertError(f'{block_type!r} cannot be used here (is its extension loaded?)', block_id)
        return node.value

    def decode_key(self, key: specs.Key, block: Mapping, path: str, values: dict, name: str | None = None):
        '''Add one key to `values` if the block says it should be written.  `name` is the field when it differs'''
        name = name or key.name
        state = block.get('extraState') or {}
        empty = state.get('empty', {})
        # A required key is forced onto new blocks and kept on loaded ones that had it
        forced = key.required and ('order' not in state or key.name in state['order'])
        if key.kind in specs.STACK_KINDS:
            children = _stack(block, name)
            if not children and key.name in empty:
                values[key.name] = empty[key.name]
            elif key.kind == 'defs':
                if children:
                    values[key.name] = self.definitions(children, _join(path, key.name))
            else:
                shape = state.get('shape', {}).get(name)
                if children or shape or forced:
                    values[key.name] = self.body(key, children, shape, _join(path, key.name))
            return
        if key.kind == 'rows' and (entries := self.rows(key.name, block)):
            values[key.name] = entries
            return
        text = block.get('fields', {}).get(name, '')
        if text != '':
            values[key.name] = _decode_scalar(key, text, block.get('id', ''))
        elif key.name in empty:
            values[key.name] = empty[key.name]
        elif forced:
            values[key.name] = key.empty

    def rows(self, name: str, block: Mapping) -> dict:
        '''The mapping typed into a key's rows; rows left completely blank are ignored'''
        block_id, fields = block.get('id', ''), block.get('fields', {})
        total = ((block.get('extraState') or {}).get('rows') or {}).get(name, 0)
        if total > MAX_VALUES:
            raise ConvertError(f'too many rows for {name}', block_id)
        label = 'other keys' if name == specs.EXTRA_KEY else name
        entries = {}
        for index in range(total):
            entry = str(fields.get(specs.row_field(name, index, 'k'), '')).strip()
            text = fields.get(specs.row_field(name, index, 'v'), '')
            if not entry:
                if text != '':
                    raise ConvertError(f'a row of {label} has a value but no name', block_id)
                continue
            if entry in entries:
                raise ConvertError(f'{entry!r} appears twice in {label}', block_id)
            entries[entry] = load_yaml(text, block_id) if text != '' else None
        return entries

    def body(self, key: specs.Key, children: list, shape: str | None, path: str):
        '''The value of a child stack: a string, a list, one mapping, or a `text` wrapper around several blocks'''
        single_literal = len(children) == 1 and children[0]['type'] == specs.LITERAL_TYPE
        if shape != 'list' and single_literal:
            return self.item(children[0], path)
        if key.kind == 'blocks' or shape == 'list':
            if not children and shape == 'str':
                return ''
            return [self.item(child, f'{path}[{i}]') for i, child in enumerate(children)]
        if len(children) == 1:
            return self.item(children[0], path)
        if not children:
            if shape == 'str':
                return ''
            return {'text': []} if key.empty is None else dict(key.empty)
        return {'text': [self.item(child, f'{path}.text[{i}]') for i, child in enumerate(children)]}

    def definitions(self, blocks: list, path: str) -> dict:
        defs = {}
        for block in blocks:
            block_id = block.get('id', '')
            if block['type'] != specs.DEF_TYPE:
                raise ConvertError(f'{block["type"]!r} cannot be used in defs', block_id)
            name = block.get('fields', {}).get(specs.NAME_FIELD, '')
            if not name:
                raise ConvertError('a definition needs a name', block_id)
            if name in defs:
                raise ConvertError(f'{name!r} is defined twice', block_id)
            state = block.get('extraState') or {}
            children = _stack(block, specs.BODY_INPUT)
            shape = state.get('shape', {}).get(specs.BODY_INPUT)
            if not children:
                defs[name] = '' if shape == 'str' else None
                self.nodes.append(Node(_join(path, name), block_id, defs[name], 'def'))
                continue
            if len(children) == 1:
                defs[name] = self.item(children[0], _join(path, name), 'def')
            else:
                defs[name] = self.body(specs.Key(name, 'block'), children, shape, _join(path, name))
        return defs

    def keys_from(self, keys, block: Mapping, path: str) -> dict:
        '''The values of a block's keys and its extra rows; a key in an extra row replaces the block's own field'''
        extra = self.rows(specs.EXTRA_KEY, block)
        values = {}
        for key in keys:
            if key.name not in extra:
                self.decode_key(key, block, path, values)
        values.update(extra)
        return _ordered(values, (block.get('extraState') or {}).get('order', []))

    def spec_block(self, spec: specs.BlockSpec, block: Mapping, path: str) -> dict:
        if not spec.modes:
            return self.keys_from(specs.all_keys(spec), block, path)
        mode = block.get('fields', {}).get(specs.MODE_FIELD) or spec.modes[0]
        if mode not in spec.modes:
            raise ConvertError(f'unknown mode {mode!r}', block.get('id', ''))
        state = dict(block.get('extraState') or {})
        # The user may have switched modes, so the source keeps the loaded key's place under the new name.  A mode key
        # kept in an extra row is not the source, so it keeps its own place.
        extra = self.rows(specs.EXTRA_KEY, block)
        source = next((name for name in state.get('order', []) if name in spec.modes and name not in extra), None)
        if 'order' in state:
            state['order'] = [mode if name == source else name for name in state['order']]
        state['empty'] = {mode if k == source else k: v for k, v in state.get('empty', {}).items()}
        relabelled = {**block, 'extraState': state}
        values = self.keys_from((*specs.LEADING_COMMON, *specs.TRAILING_COMMON), relabelled, path)
        if mode not in extra:
            self.decode_key(specs.Key(mode, spec.source_kind, required=True), relabelled, path, values,
                            specs.SOURCE_FIELD)
        return _ordered(values, state.get('order', []))

    def section(self, name: str, block: Mapping):
        '''The value of the `cache` or `server` section'''
        block_id, block_type, fields = block.get('id', ''), block['type'], block.get('fields', {})
        if block_type == specs.PLACEHOLDER_VALUE_TYPE:
            return _hidden_yaml(block, 'yaml')
        if name == 'server' and block_type == specs.SERVER_TYPE:
            return self.keys_from(specs.SERVER_SPEC.keys, block, name)
        if name == 'cache':
            if block_type == specs.CACHE_INTERNAL_TYPE:
                return PDLProgram.INTERNAL_CACHE_NAME
            if block_type == specs.CACHE_FILE_TYPE:
                return fields.get(specs.FILE_FIELD, '')
            if block_type == specs.CACHE_BUILD_TYPE:
                return [self.keys_from(specs.all_keys(specs.CACHE_BUILD_SPEC), block, 'cache[0]')]
        raise ConvertError(f'{block_type!r} cannot be used as {name}', block_id)

    def program(self, root: Mapping) -> Program:
        block_id = root.get('id', '')
        state = root.get('extraState') or {}
        hidden = _hidden_yaml(root, 'hidden') or {}
        if not isinstance(hidden, Mapping):
            raise ConvertError('the program block holds malformed hidden keys', block_id)
        values = self.keys_from([k for k in specs.PROGRAM_KEYS if k.name not in hidden], root, '')
        section_ids = {}
        for name in ('cache', 'server'):
            child = root.get('inputs', {}).get(name, {}).get('block')
            if child and _enabled(child):
                section_ids[name] = child.get('id', '')
                values[name] = self.section(name, child)
        values.update(hidden)
        order = state.get('order', ['description', 'server', 'cache'])
        return Program(_ordered(values, order), self.nodes, block_id, section_ids)


def workspace_to_program(state, dispatcher) -> Program:
    '''
    Read the program out of saved workspace state.  Only the `pdl_program` root and what hangs from it count; loose
    and disabled blocks are ignored.

    Args:
        state: what `Blockly.serialization.workspaces.save` returns
        dispatcher: the ParseDispatcher the workspace was made with, which decides what extension blocks mean
    '''
    try:
        top = state.get('blocks', {}).get('blocks', [])
        roots = [block for block in top if block['type'] == specs.PROGRAM_TYPE]
        if len(roots) != 1:
            raise ConvertError(f'the workspace needs exactly one PDL program block, found {len(roots)}')
        return _Reader(dispatcher).program(roots[0])
    except CONVERSION_ERRORS as exc:
        raise ConvertError(f'malformed workspace: {type(exc).__name__}: {exc}') from exc
    except RecursionError as exc:
        raise ConvertError('the workspace is nested too deeply') from exc


def workspace_to_yaml(state, dispatcher) -> str:
    '''The PDL file text for saved workspace state (see `workspace_to_program`)'''
    return dump_yaml(workspace_to_program(state, dispatcher).data)
