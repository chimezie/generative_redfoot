'''
Evaluation of the PDL `${ ... }` expression syntax.

A PDL string may contain `${ ... }` expressions. Anything else is literal text: prompts that contain `{`, `{#`
or `{%` must pass through untouched, so only `${` triggers Jinja and block/comment delimiters are made unlikely
to ever match.

- A string with no `${` is returned unchanged (and never parsed by Jinja).
- A string that is exactly one `${ ... }` evaluates to the typed value of the expression (int, list, bytes, ...).
- Any other string with `${ ... }` is rendered to text; trailing newlines are kept.
- Lists and dicts are evaluated recursively; every other type passes through untouched.

Expressions run in Jinja's immutable sandbox: they may read context values (which can hold request data and model
output) but not reach Python internals or change lists and dicts in place.  No evaluation may produce more than
MAX_RENDERED_CHARS characters (or items): the constructs that turn a small number into a large value (`*`, `%` and
format widths, padding methods and filters) are checked before they run, and every result is checked after.
'''

import json
import re
from collections.abc import Mapping
from functools import wraps
from string import Formatter

from jinja2 import StrictUndefined, Undefined, UndefinedError
from jinja2.sandbox import ImmutableSandboxedEnvironment

EXPR_START = '${'
EXPR_END = '}'
LEGACY_REFERENCE_PATTERN = re.compile(r'^\$(?P<variable>[^\s]+)\s*$')
MAX_RENDERED_CHARS = 32_000_000  # the largest string (or list) one evaluation may build
_WIDENING_METHODS = frozenset({'center', 'ljust', 'rjust', 'zfill', 'expandtabs'})  # str.format: see below
# Width and precision of %-format specs, after an optional mapping key: '%5d', '%(name)5d', '%.*f'
_PERCENT_WIDTH = re.compile(r'%(?:\([^)]*\))?[-#0 +]*(\d+|\*)?(?:\.(\d+|\*))?')
_NESTED_FIELD = re.compile(r'\{([^{}]*)\}')  # a replacement field inside a format spec: the `{w}` of `{:>{w}}`
_NUMBER = re.compile(r'\d+')


class OutputTooLargeError(ValueError):
    '''An expression would build a value larger than MAX_RENDERED_CHARS'''


def _too_large(size) -> bool:
    return isinstance(size, int) and not isinstance(size, bool) and size > MAX_RENDERED_CHARS


def _refuse_large_numbers(*values, **named) -> None:
    '''Refuse any whole number large enough to widen a value past the cap (used for widths and padding)'''
    if any(_too_large(value) for value in (*values, *named.values())):
        raise OutputTooLargeError(f'an expression may build at most {MAX_RENDERED_CHARS:,} characters')


def _check_width_arguments(value, *args, **kwargs) -> None:
    '''For filters whose arguments are widths (`center`, `indent`)'''
    _refuse_large_numbers(*args, **kwargs)


def _check_repetition(left, right) -> None:
    '''`'a' * n` or `[x] * n`: the result's length is known before it is built'''
    for sized, count in ((left, right), (right, left)):
        if isinstance(sized, str | bytes | list | tuple) and isinstance(count, int) and not isinstance(count, bool):
            if len(sized) * count > MAX_RENDERED_CHARS:
                raise OutputTooLargeError(f'an expression may build at most {MAX_RENDERED_CHARS:,} characters')


def _check_str_format(template: str, args, kwargs) -> None:
    '''
    `'{:>99999999}'.format(1)` or `'{:>{}}'.format(1, n)`: widths and precisions written in a field's format spec, and
    the arguments a spec takes them from.  Other arguments may be large numbers (`'{}'.format(5551234567)`).

    Args:
        template: the string whose `format` / `format_map` is called
        args: positional arguments (for `format_map`, a one-item tuple holding the mapping)
        kwargs: keyword arguments
    '''
    if len(args) == 1 and isinstance(args[0], Mapping) and not kwargs:  # format_map, or format with one mapping
        named = {**args[0]}
    else:
        named = kwargs
    automatic = 0  # the next argument a bare `{}` takes; the field itself comes before the fields in its spec

    def argument(name: str):
        nonlocal automatic
        if name == '':
            automatic += 1
            return args[automatic - 1] if automatic - 1 < len(args) else None
        key = re.split(r'[.\[]', name, maxsplit=1)[0]  # `{w[0]}`, `{w.real}`: the whole argument is checked
        if key.isdigit():
            return args[int(key)] if int(key) < len(args) else None
        return named.get(key)

    for _, field, spec, _ in Formatter().parse(template):
        if field is None:  # literal text
            continue
        argument(field)  # keeps the automatic numbering in step
        nested = _NESTED_FIELD.findall(spec or '')
        written = _NESTED_FIELD.sub('', spec or '')
        values = [number for name in nested for number in _numbers_in(argument(name))]
        _refuse_large_numbers(*(int(number) for number in _NUMBER.findall(written)), *values)


def _numbers_in(value, depth: int = 3):
    '''The value itself, and the items of a list, tuple or mapping (a few levels down), for width checks'''
    yield value
    if depth and isinstance(value, Mapping):
        value = value.values()
    if depth and isinstance(value, list | tuple | type({}.values())):
        for item in value:
            yield from _numbers_in(item, depth - 1)


def _check_percent_format(template, args) -> None:
    '''
    `'%0*d' % (n, 1)`, `'%99999999d' % 1` or `'%(a)99999999d' % {'a': 1}`: widths written in the template or taken
    from the arguments.
    '''
    if not isinstance(template, str):
        return
    specs = _PERCENT_WIDTH.findall(template)
    _refuse_large_numbers(*(int(part) for spec in specs for part in spec if part.isdigit()))
    if any('*' in spec for spec in specs):
        _refuse_large_numbers(*(args if isinstance(args, tuple) else (args,)))


class _BoundedEnvironment(ImmutableSandboxedEnvironment):
    '''The immutable sandbox, refusing operations that would build a value past MAX_RENDERED_CHARS'''

    intercepted_binops = frozenset({'*', '%'})

    def call_binop(self, context, operator, left, right):
        if operator == '*':
            _check_repetition(left, right)
        else:
            _check_percent_format(left, right)
        return super().call_binop(context, operator, left, right)

    def call(__self, __context, __obj, *args, **kwargs):  # noqa: N805 (Jinja's own signature)
        owner, name = getattr(__obj, '__self__', None), getattr(__obj, '__name__', '')
        if isinstance(owner, str) and name in _WIDENING_METHODS:
            _refuse_large_numbers(*args, **kwargs)
        return super().call(__context, __obj, *args, **kwargs)

    def wrap_str_format(self, value):
        '''
        Jinja replaces `str.format` / `str.format_map` with a sandboxed wrapper when the attribute is read, so `call`
        never sees the string; check the widths in the wrapper instead.
        '''
        wrapper = super().wrap_str_format(value)
        if wrapper is None:
            return None
        template = value.__self__

        @wraps(wrapper)
        def bounded(*args, **kwargs):
            _check_str_format(template, args, kwargs)
            return wrapper(*args, **kwargs)

        return bounded


def _bounded_filter(filter_function, check):
    '''Wrap a Jinja filter so `check(value, *args, **kwargs)` runs first'''

    @wraps(filter_function)
    def bounded(value, *args, **kwargs):
        check(value, *args, **kwargs)
        return filter_function(value, *args, **kwargs)

    return bounded

# Only `${` and `}` delimit expressions. Block and comment delimiters are given absurd spellings so that `{%` and
# `{#` in ordinary prompt text are treated as plain text instead of being parsed as Jinja constructs.
_ENV = _BoundedEnvironment(  # read-only: no `.append`, `.update`, ... on context values
    variable_start_string=EXPR_START,
    variable_end_string=EXPR_END,
    block_start_string='{%%%%%PDL%%%%%%%%%%',
    block_end_string='%%%%%PDL%%%%%%%%%%}',
    comment_start_string='{#####PDL#####',
    comment_end_string='#####PDL#####}',
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
for _name in ('center', 'indent'):
    _ENV.filters[_name] = _bounded_filter(_ENV.filters[_name], _check_width_arguments)
_ENV.filters['format'] = _bounded_filter(
    _ENV.filters['format'], lambda value, *args, **_: _check_percent_format(value, args)
)


def _scope_for_jinja(scope: Mapping) -> dict:
    '''The context variables plus the accumulated messages, exposed as pdl_context (overriding any context key)'''
    return {**scope, 'pdl_context': scope.get('_') or []}


def _is_single_expression(parsed) -> bool:
    '''True when the whole string is one `${ ... }` (one Jinja output node, no surrounding text)'''
    from jinja2 import nodes  # noqa: PLC0415

    body = parsed.body
    return (
        len(body) == 1
        and isinstance(body[0], nodes.Output)
        and len(body[0].nodes) == 1
        and not isinstance(body[0].nodes[0], nodes.TemplateData)
    )


def _evaluate_string(value: str, scope: Mapping):
    if EXPR_START not in value:  # fast path: no expression syntax at all, so never hand it to Jinja
        return value
    jinja_scope = _scope_for_jinja(scope)
    try:
        parsed = _ENV.parse(value)
        if _is_single_expression(parsed):
            result = _ENV.compile_expression(value[len(EXPR_START) : -len(EXPR_END)], undefined_to_none=False)(
                jinja_scope
            )
            if isinstance(result, Undefined):
                raise UndefinedError(str(result))
        else:
            result = _ENV.from_string(value).render(jinja_scope)
        if isinstance(result, str | bytes | list | tuple | dict) and len(result) > MAX_RENDERED_CHARS:
            raise OutputTooLargeError(f'an expression may build at most {MAX_RENDERED_CHARS:,} characters')
        return result
    except Exception as exc:  # any failure here is the author's expression; Exception excludes KeyboardInterrupt
        raise ValueError(f'Error evaluating expression {value!r}: {type(exc).__name__}: {exc}') from exc


def evaluate(value, scope: Mapping):
    '''
    Evaluate every `${ ... }` expression in a value written in a PDL file.

    Strings, lists and dicts are traversed; other values (bytes, numbers, files, variables) pass through unchanged.
    `scope` is the execution context; its `'_'` message list is exposed to expressions as `pdl_context`.
    '''
    if isinstance(value, str):
        return _evaluate_string(value, scope)
    if isinstance(value, list):
        return [evaluate(item, scope) for item in value]
    if isinstance(value, dict):
        return {key: evaluate(item, scope) for key, item in value.items()}
    return value


def stringify(value) -> str:
    '''Text for a value headed into a message or a joined result: lists/dicts as JSON, bytes decoded, None empty'''
    if isinstance(value, str):
        return value
    if value is None:
        return ''
    if isinstance(value, bytes | bytearray):
        return bytes(value).decode('utf-8', errors='replace')
    if isinstance(value, list | tuple | dict):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def resolve_variable_reference(value, scope: Mapping):
    '''
    Resolve the legacy variable reference `{ $name }` (a one-entry mapping whose key is `$name`).

    Anything that is not such a mapping is returned unchanged, so this is safe to call on every read value.
    '''
    if isinstance(value, Mapping) and len(value) == 1:
        key = next(iter(value))
        if isinstance(key, str) and (match := LEGACY_REFERENCE_PATTERN.match(key)):
            name = match.group('variable')
            if name not in scope:
                raise ValueError(f'Unknown variable {name!r} referenced by {{ ${name} }}')
            return scope[name]
    return value
