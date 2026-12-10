'''
The supported extension-author surface for Generative Redfoot.

Extension authors can import the block bases, the dispatcher and registry helpers, the model block, the WordLoom
helpers and the in-memory backend from here. `run_pdl` is a small test helper that runs a PDL program against that
backend. Importing this module does not import mlx.

A block that opens a file should resolve its path with `contained_path` (as `self._open_path(path, what)` on a block),
which keeps it inside the program's directory; opening a file without it bypasses containment.
'''

from dataclasses import dataclass

import yaml

from generative_redfoot import prompts
from generative_redfoot.cli import make_dispatcher, make_program
from generative_redfoot.expressions import evaluate, stringify
from generative_redfoot.extensions.loom import WorldLoomRead
from generative_redfoot.extensions.mlx import MLXModelEvaluation
from generative_redfoot.generation import GenerationDefaults, InMemoryBackend
from generative_redfoot.object_pdl_model import (
    ParseDispatcher,
    PDLBlock,
    PDLModel,
    PDLObject,
    PDLStructuredBlock,
    validate_block_keys,
)
from generative_redfoot.paths import contained_path

__all__ = [
    'GenerationDefaults',
    'InMemoryBackend',
    'MLXModelEvaluation',
    'PDLBlock',
    'PDLModel',
    'PDLObject',
    'PDLRun',
    'PDLStructuredBlock',
    'ParseDispatcher',
    'WorldLoomRead',
    'contained_path',
    'evaluate',
    'make_dispatcher',
    'make_program',
    'prompts',
    'run_pdl',
    'stringify',
    'validate_block_keys',
]


@dataclass
class PDLRun:
    '''The result of `run_pdl`: the program result, its final context and the in-memory backend used'''

    result: object
    context: dict
    backend: InMemoryBackend


def run_pdl(pdl, *, blocks=(), responses=('ok',), context=None, base_dir=None, allow_any_path=False) -> PDLRun:
    '''
    Build and run a PDL program with an in-memory backend.

    `pdl` is YAML text or an already-parsed mapping, `blocks` are extension classes registered on the dispatcher,
    `responses` are the backend's replies, and `context` is the initial evaluation environment.  Files are opened from
    `base_dir` (default: the current directory); `allow_any_path=True` lets the program open files elsewhere, with a
    warning, as `--allow-any-path` does for the CLI.
    '''
    program_yaml = yaml.safe_load(pdl) if isinstance(pdl, str) else pdl
    dispatcher = make_dispatcher()
    for block in blocks:
        dispatcher.register(block)
    backend = InMemoryBackend(responses)
    program = make_program(
        program_yaml, dispatcher, backend, GenerationDefaults(), {}, context or {}, base_dir=base_dir,
        allow_any_path=allow_any_path,
    )
    result = program.execute()
    return PDLRun(result, program.evaluation_environment, backend)
