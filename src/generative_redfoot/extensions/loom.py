'''
The `read_from_wordloom` block: prompt text from a WordLoom (TOML) file, with `{markers}` filled from the context.

A loom named by bare filename is looked up in the prompts directory (`prompts.prompts_dir()`); any other path is
resolved from the program's base_dir.  Either way the loom file must be inside base_dir or the prompts directory.
'''

import os
from collections.abc import Mapping
from pathlib import Path

from generative_redfoot import prompts
from generative_redfoot.object_pdl_model import PDLObject, PDLStructuredBlock
from generative_redfoot.paths import contained_path


class WorldLoomRead(PDLObject, PDLStructuredBlock):
    '''
    PDL block for reading sections for a prompt from a WordLoom (TOML) file

    Example:
        >>> import yaml
        >>> from generative_redfoot.object_pdl_model import PDL3, PDLProgram
        >>> p = PDLProgram(yaml.safe_load(PDL3))
        >>> p.cache
        'prompt_cache.safetensors'
        >>> p.text[0]
        Wordloom('question answer' from file.loom [outputs to context as user])
    '''

    KEYS = frozenset({'read_from_wordloom', 'items'})
    TRIGGER_KEYS = frozenset({'read_from_wordloom'})

    def __init__(self, pdl_block: Mapping, program: PDLObject):
        self.program = program
        self.loom_file = pdl_block['read_from_wordloom']
        self.language_items = pdl_block['items']
        self._get_common_attributes(pdl_block)

    def __repr__(self):
        return f"Wordloom('{self.language_items}' from {self.loom_file} [{self.descriptive_text()}])"

    def execute(self, context: dict, verbose: bool = False):
        self._execute_defs(context, verbose)
        names = self.language_items.split()
        loom_path, inclusion_base = self._loom_path()
        entries = [(name, prompts.load(loom_path, name, base_dir=inclusion_base)) for name in names]
        if verbose:
            self._say(f'Expanding {names} from {self.loom_file}')
            self._say('Loom markers: ', ', '.join(str(entry.markers) for _, entry in entries))
        content = '\n'.join(WorldLoomRead.get_loom_entry(entry, context, name) for name, entry in entries)
        self._handle_execution_contribution(content, context)
        return content

    def _loom_path(self) -> tuple[Path, Path | None]:
        '''
        The contained, resolved loom file and the base directory for its file inclusions.

        A bare filename is looked up in the prompts directory and its inclusions resolve from the project root (as
        `prompts.load` does); any other path is resolved from base_dir and its inclusions from the loom's directory.
        '''
        program = self.program
        base_dir = getattr(program, 'base_dir', None) or Path.cwd()
        roots = [base_dir, prompts.prompts_dir()]
        name = os.fspath(self.loom_file) if isinstance(self.loom_file, str | os.PathLike) else self.loom_file
        bare = isinstance(name, str) and '/' not in name and os.sep not in name
        requested = prompts.prompts_dir() / name if bare and name else name
        allow_any = getattr(program, 'allow_any_path', False)
        path = contained_path(requested, roots, allow_any=allow_any, what='loom file')
        return path, prompts.project_root() if bare else None

    @staticmethod
    def get_loom_entry(loom_entry, context: Mapping, key: str = '') -> str:
        '''
        Render a language_item using marker values from the context. Items with neither markers nor file bindings
        are returned as plain text (unformatted), so literal braces in such prompts are left alone.
        '''
        if not (loom_entry.markers or loom_entry.file_bindings):
            return str(loom_entry)
        # A marker that is also a file inclusion is filled from the file; a context value of that name overrides it
        missing = [m for m in loom_entry.markers if m not in context and m not in loom_entry.file_bindings]
        if missing:
            raise KeyError(f'Wordloom item {key!r} needs context variable(s) {missing}')
        return loom_entry.render(**{m: context[m] for m in loom_entry.markers if m in context})


WordLoomRead = WorldLoomRead  # correctly-spelled alias; the original name is kept for existing importers
