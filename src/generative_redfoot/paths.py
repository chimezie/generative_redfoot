'''
File containment: the one check a path passes before a PDL program opens a file.

Paths reach file-opening blocks from three places with different authority: the PDL file (written by the program's
author), a request (form fields, bodies) and model output (a `def` on a model block, then `read`).  Only the author and
the operator may choose files, so every path is resolved and must land inside an allowed root, normally the program's
`base_dir`.  The check runs when the file is opened, because an expression can build a path after parsing.

`contained_path` returns the resolved path, so the caller opens exactly what was checked.  A refusal never names the
path, since it may carry request data; a missing file inside a root is still named, so a local run says what it could
not find (a service's error handler keeps that name out of responses).  The operator may loosen the check for a
trusted local run (`allow_any`), which is logged.

Extension blocks that open files should call `contained_path` too: opening a file without it bypasses containment.
'''

import logging
import os
from pathlib import Path

from generative_redfoot.service_utils import ClientInputError

logger = logging.getLogger(__name__)


class OutsideRootsError(ValueError):
    '''A path resolves outside every allowed directory (the message never names it)'''


def contained_path(path, roots, *, allow_any: bool = False, what: str = 'file') -> Path:
    '''
    Resolve `path` and require it to be inside one of `roots`; return the resolved path.

    Args:
        path: a `str` or path-like value; a relative path is joined to the first root
        roots: the directories files may be opened from (resolved here, so a symlinked root still matches)
        allow_any: let a path outside every root through, with a warning (the operator's opt-out)
        what: what the path names, for messages (e.g. `'PDF file'`)

    Raises:
        ClientInputError: the path holds a NUL byte (request data, so a service answers 400)
        OutsideRootsError: the path is outside every root (a ValueError)
        ValueError: the path is not a non-empty string or path-like value, or cannot be resolved
        FileNotFoundError: the path is inside a root (or allowed anyway) but does not exist; this message names it
    '''
    if isinstance(path, bytes) or not isinstance(path, str | os.PathLike):  # no file descriptors or byte paths
        raise ValueError(f'{what} got an empty/invalid path: expected a file path, not {type(path).__name__}')
    text = os.fspath(path)
    if not isinstance(text, str) or not text:
        raise ValueError(f'{what} got an empty/invalid path')
    if '\x00' in text:
        raise ClientInputError(f'{what} got an empty/invalid path')
    resolved_roots = [Path(root).resolve() for root in roots]
    if not resolved_roots:
        raise ValueError(f'no directory is allowed for {what}')
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = resolved_roots[0] / candidate
    try:
        resolved = candidate.resolve(strict=True)  # follows links; fails on a missing file, a dangling link or a loop
        missing = False
    except (OSError, RuntimeError):
        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError):
            raise ValueError(f'{what} path cannot be resolved') from None
        missing = True
    if not any(resolved.is_relative_to(root) for root in resolved_roots):
        if not allow_any:
            raise OutsideRootsError(f'{what} is outside the allowed directories')
        logger.warning('Opening a %s outside the allowed directories (allow_any_path is on)', what)
    if missing:
        raise FileNotFoundError(f'{what} does not exist: {resolved}')
    return resolved
