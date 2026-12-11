'''
The editor's view of the file system: PDL files under one root directory, and nothing else.

Every name that arrives from the browser is resolved (following symlinks) and must stay inside the root, with the
same check (`paths.contained_path`) the interpreter applies to files a program names.  Saving is atomic, and a version
token (a hash of the content that was opened) keeps the editor from silently overwriting a file that changed on disk in
the meantime.
'''

import hashlib
import os
import tempfile
from pathlib import Path

from generative_redfoot.paths import OutsideRootsError, contained_path

SUFFIXES = ('.pdl', '.yaml', '.yml')
SKIPPED_DIRS = frozenset({'node_modules', '__pycache__', 'venv', 'dist', 'build'})  # plus anything starting with `.`
MAX_FILE_BYTES = 1_000_000
MAX_LISTED = 1000


class FileError(Exception):
    '''A refused or failed file operation; `status` is the HTTP status that describes it'''

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def version_of(text: str) -> str:
    '''The version token of a file's content'''
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class FileStore:
    '''PDL files under a root directory, addressed by `/`-separated paths relative to it'''

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(f'{self.root} is not a directory')

    def resolve(self, name: str) -> Path:
        '''
        The real path for a name from the browser, which may not exist yet.

        Raises FileError for anything that is not a visible PDL / YAML file inside the root.
        '''
        if not name or '\0' in name or Path(name).is_absolute():
            raise FileError('give a file path relative to the editor root')
        if any(part.startswith('.') for part in Path(name).parts):
            raise FileError('hidden files and `..` are not allowed')
        try:
            path = contained_path(name, [self.root])
        except FileNotFoundError:  # inside the root but not there yet: a file about to be created
            path = (self.root / name).resolve()
        except OutsideRootsError:
            raise FileError('that path leaves the editor root', 403) from None
        except ValueError:  # unresolvable: a symlink loop, a name that is too long
            raise FileError('that path cannot be used') from None
        # Checked on both names, so a `.pdl` symlink cannot expose some other kind of file
        if Path(name).suffix.lower() not in SUFFIXES or path.suffix.lower() not in SUFFIXES:
            raise FileError(f'only {", ".join(SUFFIXES)} files can be edited')
        return path

    def list(self) -> list[str]:
        '''The editable files under the root, sorted (at most MAX_LISTED); symlinked directories are not entered'''
        found = []
        for folder, subfolders, names in os.walk(self.root):
            subfolders[:] = sorted(d for d in subfolders if not d.startswith('.') and d not in SKIPPED_DIRS)
            for name in sorted(names):
                relative = (Path(folder) / name).relative_to(self.root).as_posix()
                try:
                    if self.resolve(relative).is_file():
                        found.append(relative)
                except (FileError, OSError):
                    continue
                if len(found) >= MAX_LISTED:
                    return found
        return found

    def read(self, name: str) -> str:
        '''The text of a file'''
        path = self.resolve(name)
        try:
            if not path.is_file():
                raise FileError(f'{name} does not exist', 404)
            if path.stat().st_size > MAX_FILE_BYTES:
                raise FileError(f'{name} is too large to edit', 413)
            return path.read_bytes().decode('utf-8')
        except UnicodeDecodeError as exc:
            raise FileError(f'{name} is not UTF-8 text', 422) from exc
        except OSError as exc:
            raise FileError(f'{name} cannot be read', 403) from exc

    def write(self, name: str, text: str, version: str | None = None) -> str:
        '''
        Save a file atomically and return its new version.

        Args:
            name: path relative to the root; its directory must already exist
            text: the new content
            version: the version that was opened, or None to create a file that must not exist yet
        '''
        path = self.resolve(name)
        data = text.encode('utf-8')
        if len(data) > MAX_FILE_BYTES:
            raise FileError('the program is too large to save', 413)
        try:  # before Python 3.14 these raise, rather than return False, for e.g. a name that is too long
            has_parent, exists = path.parent.is_dir(), path.exists()
        except OSError as exc:
            raise FileError(f'{name} cannot be written', 403) from exc
        if not has_parent:
            raise FileError(f'the directory for {name} does not exist', 404)
        if version is None and exists:
            raise FileError(f'{name} already exists', 409)
        if version is not None and (not exists or version_of(self.read(name)) != version):
            raise FileError(f'{name} changed on disk since it was opened', 409)
        try:
            self._replace(path, data, path.stat().st_mode & 0o777 if exists else None)
        except OSError as exc:
            raise FileError(f'{name} cannot be written', 403) from exc
        return version_of(text)

    @staticmethod
    def _replace(path: Path, data: bytes, mode: int | None):
        '''Write beside the target and rename over it, keeping the target's permissions (or the umask's default)'''
        if mode is None:
            umask = os.umask(0)
            os.umask(umask)
            mode = 0o666 & ~umask
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix='.redfoot-', suffix='.tmp')
        try:
            with os.fdopen(handle, 'wb') as file:
                file.write(data)
            os.chmod(temporary, mode)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
