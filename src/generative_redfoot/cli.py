'''
Command-line interface for Generative Redfoot: a generative, conversational workflow and multi-agent system using
PDL (Prompt Declaration Language) and MLX.

This module provides:
1. Cache preparation: runs the `content_model` directive in a PDL `cache` section to build a named prefix cache
2. Model evaluation: wires the MLX backend and sampling defaults into the PDL program and executes it
3. Service orchestration: serves the program over FastAPI when the PDL file has a `server` section (`build_app`)
'''

import asyncio
import importlib.util
import logging
import sys
import tempfile
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from uuid import uuid4

import click
import uvicorn
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import Response

from generative_redfoot.extensions.loom import WorldLoomRead
from generative_redfoot.extensions.mlx import CachePrep, MLXAPSModel, MLXModelEvaluation
from generative_redfoot.generation import GenerationDefaults, MLXBackend
from generative_redfoot.limits import DeadlineExceededError, LimitExceededError, Limits, RequestBudget
from generative_redfoot.object_pdl_model import (
    ParseDispatcher,
    PDFRead,
    PDLProgram,
    PDLRead,
    PDLRepeat,
    PDLText,
    validate_block_keys,
)
from generative_redfoot.pdf_text import MissingDependencyError
from generative_redfoot.service_utils import (
    BodySizeLimit,
    ClientInputError,
    install_problem_handlers,
    problem,
    problem_response,
)


def make_dispatcher() -> ParseDispatcher:
    dispatcher = ParseDispatcher()
    dispatcher.DISPATCH_RESOLUTION_ORDER = []  # build the order below, so register can report conflicts
    dispatcher.register(PDLRead)
    dispatcher.register(WorldLoomRead)
    dispatcher.register(PDLRepeat)
    dispatcher.register(PDLText)
    dispatcher.register(CachePrep)
    dispatcher.register(MLXModelEvaluation)
    dispatcher.register(MLXAPSModel)
    dispatcher.register(PDFRead)
    return dispatcher


def _load_extension(value: str):
    '''Load a .py extension file (resolved from the current directory) or an importable module name'''
    if not value.endswith('.py'):
        return importlib.import_module(value)
    path = Path(value).resolve()
    module_name = f'generative_redfoot_extension_{path.stem}'
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load extension file {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # dataclasses and type hints look the module up by name
    sys.path.insert(0, str(path.parent))  # so the plugin can import modules beside it
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    finally:
        try:
            sys.path.remove(str(path.parent))
        except ValueError:
            pass
    return module


def _apply_extension(module, dispatcher: ParseDispatcher):
    '''Apply a module's register(dispatcher) hook, or the classes in its BLOCKS iterable'''
    register = getattr(module, 'register', None)
    if callable(register):
        register(dispatcher)
        return
    blocks = getattr(module, 'BLOCKS', None)
    if blocks is not None:
        for klass in blocks:
            dispatcher.register(klass)
        return
    raise ValueError(f'{getattr(module, "__name__", module)!r} must define register(dispatcher) or BLOCKS')


def load_extensions(extensions, dispatcher: ParseDispatcher, verbose: bool = False):
    '''Load and apply each --extension value in order, turning any failure into a clean click error'''
    for value in extensions:
        try:
            _apply_extension(_load_extension(value), dispatcher)
        except Exception as exc:  # noqa: BLE001 (each extension failure becomes one clean error)
            if verbose:
                raise
            raise click.ClickException(f'extension {value}: {exc}') from exc


def make_program(
    program_yaml: dict,
    dispatcher,
    backend,
    defaults,
    cache_lookup: dict,
    initial_context: dict | None = None,
    base_dir=None,
    allow_any_path=False,
) -> PDLProgram:
    '''
    Instantiate a PDL program with the runtime wiring its MLX blocks need.

    Args:
        base_dir: the directory files are opened from (default: the working directory)
        allow_any_path: let the program open files outside base_dir, with a warning; never set for services
    '''
    program = PDLProgram(
        program_yaml, dispatcher=dispatcher, initial_context=initial_context, base_dir=base_dir,
        allow_any_path=allow_any_path,
    )
    program.backend, program.defaults, program.cache_lookup = backend, defaults, cache_lookup
    return program


ALLOW_ANY_PATH_OPTION = '--allow-any-path'  # the local-only opt-out from file containment (paths.py)
CACHE_SHAPE_ERROR = 'cache must be a list with one mapping whose `text` list ends with a `content_model` block'


def check_cache_shape(cache) -> Mapping:
    '''
    Check the layout of a `cache` section that builds a prefix cache, without building anything, and return its
    mapping.  Raises ValueError for a wrong layout or an unknown key.
    '''
    if not isinstance(cache, list) or not cache or not isinstance(cache[0], Mapping):
        raise ValueError(CACHE_SHAPE_ERROR)
    cache_config = cache[0]
    text_items = cache_config.get('text')
    if (
        not isinstance(text_items, list)
        or not text_items
        or not isinstance(text_items[-1], Mapping)
        or 'content_model' not in text_items[-1]
    ):
        raise ValueError(CACHE_SHAPE_ERROR)
    # Validate the content_model's keys before CachePrep reads its name/file, so a typo gets the useful suggestion
    validate_block_keys(text_items[-1], CachePrep)
    validate_block_keys(cache_config, PDLText)  # this text tree is built outside the dispatcher
    return cache_config


def prepare_caches(program: PDLProgram, ctx: dict, verbose: bool) -> dict:
    '''
    If the program's `cache` section defines a `content_model`, run it to create the prefix cache file and
    return the {cache name: cache file} lookup for model blocks to reference.
    '''
    if not program.cache or isinstance(program.cache, str):
        return {}
    cache_config = check_cache_shape(program.cache)
    cache_text = PDLText(cache_config, program)  # instantiates CachePrep via the dispatcher
    cache_text.resolve_roles()  # this text tree is built outside the program, so resolve its roles here too
    cache_prep = cache_text[-1]  # the content_model block is the last item of the cache text
    if not isinstance(cache_prep, CachePrep):
        raise ValueError(CACHE_SHAPE_ERROR)
    prefix_marker = cache_prep.prefix_marker
    # Tautological substitution, so the marker survives wordloom rendering and the prompt can be cut there
    ctx.update({prefix_marker: f'{{{prefix_marker}}}'} if prefix_marker else {})
    program.cache_lookup = {cache_prep.name: cache_prep.file}
    cache_text.execute(ctx, verbose=verbose)
    return program.cache_lookup

def build_app(
    program_yaml: dict,
    dispatcher,
    backend,
    defaults,
    cache_lookup: dict,
    base_context: dict | None = None,
    verbose: bool = False,
    logger: logging.Logger | None = None,
    base_dir=None,
) -> FastAPI:
    '''
    Create the FastAPI app that runs the PDL program once per POST request (request body -> context marker).

    Requests run quietly and never verbose, whatever `verbose` says, and the log gets no request values (prompts,
    completions, form fields and their names, uploads, header values): in a medical deployment they are PHI.

    Args:
        base_context: operator variables (`-v`); a form field cannot override them
        verbose: accepted for compatibility; it no longer changes how requests run
        logger: the service logger (see `configure_service_logging`)
        base_dir: the directory the program may open files from

    Raises:
        ValueError: a limit in the `server` section is not a positive number (see limits.py)
    '''
    server_config = program_yaml['server']
    request_body_marker = server_config['request_body_marker']
    expected_content_type = server_config.get('content_type')
    logger = logger or logging.getLogger(f'{__name__}.generative_redfoot_service')
    base_context = base_context or {}
    limits = Limits.from_server(server_config)
    defaults = replace(defaults, max_tokens_ceiling=limits.max_tokens)  # a request cannot raise max_tokens past it
    in_flight = 0  # requests being handled; one event loop, so a plain counter is enough
    generation_lock = asyncio.Lock()  # MLX generation runs one request at a time
    # One fixed worker thread: MLX streams are thread-local, so all model work for every request stays on it
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='redfoot-generation')
    app = FastAPI()
    install_problem_handlers(app)  # framework errors (bad form, unknown path) are problem+json too
    app.add_middleware(BodySizeLimit, max_bytes=limits.max_request_bytes)  # 413, however the body is sent

    @app.post(server_config['path'])
    async def process_request(request: Request) -> Response:
        '''
        Run the PDL program with the request body bound to `request_body_marker` (and, for form posts, each form
        field bound to its name) and return the final assistant message as plain text.
        Errors are problem+json: 400 for bad request data, 415 for an unexpected content type, 422 for a request
        that goes over `max_repeat_iterations` or `max_pdf_pages`, 504 past `request_timeout_seconds` and 500 for any
        other failure running the program.
        '''
        nonlocal in_flight
        request_id = uuid4()  # unique identifier for log correlation
        if in_flight >= limits.max_concurrent_requests:  # refuse at once rather than queue without bound
            logger.warning('Request %s: refused, %d requests already in flight', request_id, in_flight)
            return problem(503, incident=request_id)
        in_flight += 1
        try:
            return await handle(request, request_id)
        finally:
            in_flight -= 1

    async def handle(request: Request, request_id) -> Response:
        '''Run one admitted request (see process_request)'''
        start_time = time.time()
        budget = RequestBudget(limits)  # the deadline counts from here
        content_type = request.headers.get('content-type', '')
        form_data = {}
        # Only the kind of body is logged: header values (content-type parameters too) are request data
        kind = next((k for k in ('multipart', 'urlencoded') if k in content_type.lower()), 'raw')
        logger.info('Request %s: received a %s body', request_id, kind)
        if 'multipart/form-data' in content_type.lower():
            for key, value in (await request.form()).items():
                if hasattr(value, 'file') and hasattr(value, 'filename'):  # an UploadFile
                    try:
                        file_content = await value.read()
                    except Exception as e:  # noqa: BLE001
                        logger.warning('Request %s: could not read a file upload (%s)', request_id, type(e).__name__)
                        form_data[key] = str(value)
                        continue
                    if 'pdf' in (getattr(value, 'content_type', '') or '').lower():
                        form_data[key] = file_content  # PDFRead wants the raw bytes
                    else:
                        try:
                            form_data[key] = file_content.decode('utf-8')
                        except UnicodeDecodeError:
                            form_data[key] = file_content  # binary: leave it to the PDL program
                else:
                    form_data[key] = str(value)
            body_content = form_data.get(request_body_marker, '')
        elif 'application/x-www-form-urlencoded' in content_type.lower():
            form_data = {key: str(value) for key, value in (await request.form()).items()}
            body_content = form_data.get(request_body_marker, '')
        else:
            if expected_content_type is not None and expected_content_type.lower() not in content_type.lower():
                return problem(415, incident=request_id, detail=f'Expected {expected_content_type}')
            body_content = await request.body()
            try:
                body_content = body_content.decode('utf-8')
            except UnicodeDecodeError:
                logger.debug('Request %s: body is not valid UTF-8; keeping raw bytes (e.g. a PDF)', request_id)

        # Request data is untrusted: never let a form field replace an operator variable or the message list.  Field
        # names are request data too, but these match operator variables (or `_`), so naming them reveals nothing
        ignored_fields = [
            key for key in form_data if key == '_' or (key in base_context and key != request_body_marker)
        ]
        if ignored_fields:
            logger.warning(
                'Request %s: Ignoring form fields that would override operator variables or internal state: %s',
                request_id, ignored_fields,
            )
        initial_context = {
            **{k: v for k, v in form_data.items() if k not in ignored_fields},
            **base_context,
            request_body_marker: body_content,
        }
        logger.info('Request %s: started on a body of %d characters or bytes', request_id, len(body_content))
        try:
            request_program = make_program(
                program_yaml, dispatcher, backend, defaults, cache_lookup, initial_context, base_dir=base_dir
            )
            request_program.allow_stdin_read = False  # request data must never make the service wait for input
            request_program.quiet = True  # blocks print nothing: prompts and completions are request data
            request_program.budget = budget
            operator_names = [name for name in initial_context if name not in form_data]  # never a request's names
            logger.debug('Request %s: operator variable names: %s', request_id, operator_names)
            logger.debug('Request %s: named K/V caches: %s', request_id, cache_lookup)
            # Model work is blocking; run it off the event loop (one request at a time, in a single worker thread).
            # Never verbose: a verbose backend prints the prompt and every generated token
            # On timeout the client gets a 504 at once; the program, still running in the worker thread, starts no
            # further model calls or iterations (its budget's deadline has passed)
            async with asyncio.timeout(limits.request_timeout_seconds), generation_lock:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(executor, partial(request_program.execute, verbose=False))
            logger.info('Request %s: completed in %.1f seconds', request_id, time.time() - start_time)

            messages = request_program.evaluation_environment.get('_') or []
            if not messages or messages[-1]['role'] != 'assistant':
                raise RuntimeError('PDL program did not end with an assistant message')
            return Response(str(messages[-1]['content']), media_type='text/plain')
        except (TimeoutError, DeadlineExceededError) as e:
            return problem_response(logger, request_id, e, status=504)
        except LimitExceededError as e:  # the request asked for too much: not a service failure, so no stack frames
            logger.warning('Request %s: refused, %s', request_id, e)  # fixed text naming the limit, no request data
            return problem(422, incident=request_id, detail=str(e))
        except ClientInputError as e:
            return problem_response(logger, request_id, e, status=400)
        except Exception as e:  # noqa: BLE001
            return problem_response(logger, request_id, e)
    return app

def configure_service_logging(server_config: dict) -> tuple[logging.Logger, str]:
    log_level = str(server_config.get('log_level', 'debug')).upper()
    log_path = server_config.get('log_path', str(Path(tempfile.gettempdir()) / 'server.log'))
    logger = logging.getLogger(f'{__name__}.generative_redfoot_service')
    logger.setLevel(log_level)
    logger.handlers.clear()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path)):
        handler.setLevel(log_level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger, log_level


@click.command()
@click.option('-t', '--temperature', default=1, type=float)
@click.option(
    '-rp',
    '--repetition-penalty',
    default=0,
    type=float,
    help='The penalty factor for repeating tokens (none if not used)',
)
@click.option('--top-k', default=0, type=int, help='Sampling top_k (0 disables)')
@click.option('--top-p', default=0.95, type=float, help='Sampling top_p')
@click.option('--max-tokens', default=800, type=int, help='Max tokens')
@click.option('--min-p', default=0, type=float, help='Sampling min-p')
@click.option(
    '--trust-remote-code/--no-trust-remote-code',
    default=False,
    help='Allow models that execute custom code from their repository',
)
@click.option('--verbose/--no-verbose', default=False)
@click.option('--variables', '-v', 'variables', type=(str, str), multiple=True)
@click.option(
    '--extension',
    'extensions',
    multiple=True,
    metavar='MODULE',
    help='Load block classes from a Python module or .py file (repeatable)',
)
@click.option(
    ALLOW_ANY_PATH_OPTION,
    'allow_any_path',
    is_flag=True,
    help='Let a local run open files outside the directory of PDL_FILE (refused for services)',
)
@click.argument('pdl_file')
def main(
    temperature,
    repetition_penalty,
    top_k,
    top_p,
    max_tokens,
    min_p,
    trust_remote_code,
    verbose,
    variables,
    extensions,
    allow_any_path,
    pdl_file,
):
    '''
    Execute a PDL (Prompt Declaration Language) file: prepare any prefix caches defined in its `cache` section, run
    its blocks against MLX models, or start a web service if it has a `server` section.

    \b
    VARIABLES are key/value pairs injected into the PDL context.
    PDL_FILE is the path to the PDL program.
    '''
    defaults = GenerationDefaults(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        max_tokens=max_tokens,
        trust_remote_code=trust_remote_code,
    )
    backend = MLXBackend(trust_remote_code=trust_remote_code)
    dispatcher = make_dispatcher()
    load_extensions(extensions, dispatcher, verbose)
    with open(pdl_file) as file:
        program_yaml = yaml.safe_load(file)
    base_dir = Path(pdl_file).resolve().parent
    if allow_any_path and program_yaml.get('server'):  # a service never opens files outside its directory
        raise click.UsageError(f'{ALLOW_ANY_PATH_OPTION} is for local runs; {pdl_file} has a server section')
    ctx = dict(variables) if variables else {}
    try:
        program = make_program(
            program_yaml, dispatcher, backend, defaults, {}, ctx, base_dir=base_dir, allow_any_path=allow_any_path
        )
        cache_lookup = prepare_caches(program, ctx, verbose)
    except ValueError as e:  # mistakes in the PDL file (unknown keys or blocks, bad cache options)
        if verbose:
            raise
        raise click.ClickException(f'{pdl_file}: {e}') from e
    program.evaluation_environment = ctx

    server_config = program_yaml.get('server')
    if not server_config:
        try:
            program.execute(verbose=verbose)
        # author mistakes and missing optional packages are reported without a traceback
        except (ValueError, KeyError, FileNotFoundError, MissingDependencyError) as e:
            if verbose:
                raise
            message = e.args[0] if isinstance(e, KeyError) and e.args else e  # KeyError's repr is not helpful here
            raise click.ClickException(f'{pdl_file}: {message}') from e
        if verbose:
            print(program.evaluation_environment)
        return 0

    logger, log_level = configure_service_logging(server_config)
    if variables:
        logger.debug('Operator variables (names only): %s', [name for name, _ in variables])
    try:
        app = build_app(
            program_yaml, dispatcher, backend, defaults, cache_lookup, dict(variables), verbose, logger,
            base_dir=base_dir,
        )
    except ValueError as e:  # an invalid limit: refuse to start rather than run unbounded
        raise click.ClickException(f'{pdl_file}: {e}') from e
    host, port = server_config['host'], int(server_config['port'])
    logger.info('Starting generative redfoot service with config: %s', pdl_file)
    logger.info('Service will be available at: http://%s:%s%s', host, port, server_config['path'])
    # No access log: it records each request's URL, and a query string is request data (host comes from the PDL file)
    uvicorn.run(app, host=host, port=port, log_level=log_level.lower(), access_log=False)  # noqa: S104
    return 0


if __name__ == '__main__':
    main()
