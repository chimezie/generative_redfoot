'''
Parse-time validation of a PDL program, reported against the blocks it came from.

The interpreter checks a program by building it: `PDLProgram` dispatches every block and rejects unknown keys, unknown
blocks and missing stopping rules without running a model or opening a file.  This module reuses exactly that, so the
editor never has rules of its own that could drift from the interpreter's.

The interpreter stops at the first mistake and does not say where it was, so each block is also built on its own: the
innermost blocks that fail are the ones reported.  A placeholder (a block of an extension that was not loaded) gets a
message saying so, rather than the interpreter's, which would print the whole mapping.  The `cache` and `server`
sections are only checked by the CLI when a program is run, so their layout (and the `server` limits) is checked here
as well.
'''

from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import SimpleNamespace

from generative_redfoot.cli import check_cache_shape
from generative_redfoot.editor.convert import Program, claimer, placeholder_name
from generative_redfoot.extensions.mlx import CachePrep
from generative_redfoot.limits import Limits
from generative_redfoot.object_pdl_model import PDLProgram, PDLText

SERVER_REQUIRED = ('request_body_marker', 'path', 'host', 'port')  # what `build_app` and `main` read


@dataclass
class Issue:
    '''A problem in a program: the YAML path, the message, the block to mark and `error` or `warning`'''

    path: str
    message: str
    block_id: str = ''
    severity: str = 'error'


def _message(exc: Exception) -> str:
    if isinstance(exc, KeyError) and exc.args:
        return f'missing the required key {exc.args[0]!r}'
    return str(exc) or type(exc).__name__


def _failure(build) -> str | None:
    '''The message of the error `build()` raises, or None.  Block constructors may raise anything'''
    try:
        build()
    except Exception as exc:  # noqa: BLE001 (a broken block, built-in or extension, becomes an issue)
        return _message(exc)
    return None


def _block_issues(program: Program, dispatcher) -> list[Issue]:
    '''Build each block alone and keep the failures that no failure inside them explains'''
    stand_in = SimpleNamespace(dispatcher=dispatcher)  # constructors need only the program's dispatcher
    failures = []
    for node in program.nodes:
        if isinstance(node.value, str) and node.position == 'item':
            continue
        if node.placeholder and not (isinstance(node.value, Mapping) and claimer(dispatcher, node.value)):
            name = placeholder_name(node.value)
            message = f'no loaded block type claims `{name}`; start the editor with --extension to edit this block'
        elif node.position == 'item':
            message = _failure(lambda value=node.value: dispatcher.handle(value, stand_in))
        elif isinstance(node.value, Mapping):  # a `defs` value is a block only if some class claims it
            message = _failure(lambda value=node.value: dispatcher.build({**value, 'contribute': []}, stand_in))
        else:
            continue
        if message:
            failures.append(Issue(node.path, message, node.block_id))

    def contains(outer: str, inner: str) -> bool:
        return inner != outer and inner.startswith((f'{outer}.', f'{outer}['))

    return [issue for issue in failures if not any(contains(issue.path, other.path) for other in failures)]


def _cache_issues(program: Program, dispatcher) -> list[Issue]:
    cache = program.data.get('cache')
    if not cache or isinstance(cache, str):
        return []

    def build():
        text = PDLText(check_cache_shape(cache), SimpleNamespace(dispatcher=dispatcher))
        if not isinstance(text[-1], CachePrep):
            raise ValueError('the last item of the cache text must be a `content_model` block')

    message = _failure(build)
    return [Issue('cache', message, program.section_ids.get('cache', program.root_id))] if message else []


def _server_issues(program: Program) -> list[Issue]:
    if 'server' not in program.data:
        return []
    server, block_id = program.data['server'], program.section_ids.get('server', program.root_id)
    if not server:  # the CLI treats an empty section as "not a service"
        return []
    if not isinstance(server, Mapping):
        return [Issue('server', 'server must be a mapping', block_id)]
    issues = [
        Issue(f'server.{key}', f'server needs {key!r}', block_id)
        for key in SERVER_REQUIRED
        if server.get(key) in (None, '')
    ]
    if server.get('port') not in (None, ''):
        try:
            int(server['port'])
        except (TypeError, ValueError):
            issues.append(Issue('server.port', f'port must be a number, got {server["port"]!r}', block_id))
    for key in server.keys() & {limit.name for limit in fields(Limits)}:  # the service refuses to start on these
        try:
            Limits.from_server({key: server[key]})
        except ValueError as exc:
            issues.append(Issue(f'server.{key}', str(exc), block_id))
    return issues


def _placement_issues(program: Program) -> list[Issue]:
    '''`content_model` builds a cache, so it belongs at the end of the `cache` section's text'''
    cache = program.data.get('cache')
    last = ''
    if isinstance(cache, list) and cache and isinstance(cache[0], Mapping) and isinstance(cache[0].get('text'), list):
        last = f'cache[0].text[{len(cache[0]["text"]) - 1}]'
    return [
        Issue(node.path, 'content_model belongs last in the cache section', node.block_id, 'warning')
        for node in program.nodes
        if isinstance(node.value, Mapping) and 'content_model' in node.value and node.path != last
    ]


def check(program: Program, dispatcher) -> list[Issue]:
    '''
    Every problem found in a program, without running it.

    Args:
        program: what `convert.workspace_to_program` returns
        dispatcher: the ParseDispatcher the program will be run with
    '''
    issues = _block_issues(program, dispatcher)
    cache_issues = _cache_issues(program, dispatcher)
    if any(issue.path.startswith('cache') for issue in issues):
        cache_issues = []  # a block inside the cache is already reported
    issues += cache_issues + _server_issues(program) + _placement_issues(program)
    # Whatever the per-block pass cannot see (top-level keys, `defs` shapes) shows up when the whole program is built
    if not any(issue.severity == 'error' and issue.path.startswith(('text', 'defs')) for issue in issues):
        if message := _failure(lambda: PDLProgram(program.data, dispatcher=dispatcher)):
            issues.append(Issue('', message, program.root_id))
    return issues
