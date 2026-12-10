'''The editor may only touch PDL files inside its root, and must not clobber changes made elsewhere.'''

import os
import stat

import pytest

from generative_redfoot.editor.files import MAX_FILE_BYTES, FileError, FileStore, version_of


@pytest.fixture
def root(tmp_path):
    root = tmp_path / 'root'
    (root / 'sub').mkdir(parents=True)
    (root / 'a.pdl').write_text('text: a\n')
    (root / 'sub' / 'b.yaml').write_text('text: b\n')
    (root / 'notes.txt').write_text('not a program')
    (root / '.hidden').mkdir()
    (root / '.hidden' / 'c.pdl').write_text('text: c\n')
    (tmp_path / 'secret.pdl').write_text('text: secret\n')
    return root


def test_lists_only_visible_pdl_files(root):
    (root / 'escape.pdl').symlink_to(root.parent / 'secret.pdl')
    (root / 'disguised.pdl').symlink_to(root / 'notes.txt')
    assert FileStore(root).list() == ['a.pdl', 'sub/b.yaml']


@pytest.mark.parametrize(
    'name',
    ['', '../secret.pdl', 'sub/../../secret.pdl', '/etc/passwd.pdl', '.hidden/c.pdl', 'notes.txt', 'a\0.pdl',
     'escape.pdl', 'linked/secret.pdl', 'disguised.pdl', 'x' * 5000 + '.pdl'],
)
def test_refuses_paths_outside_the_rules(root, name):
    (root / 'escape.pdl').symlink_to(root.parent / 'secret.pdl')
    (root / 'linked').symlink_to(root.parent)
    (root / 'disguised.pdl').symlink_to(root / 'notes.txt')
    store = FileStore(root)
    with pytest.raises(FileError):
        store.read(name)
    with pytest.raises(FileError):
        store.write(name, 'text: x\n')
    assert (root.parent / 'secret.pdl').read_text() == 'text: secret\n'


def test_saving_needs_the_version_that_was_opened(root):
    store = FileStore(root)
    opened = version_of(store.read('a.pdl'))
    (root / 'a.pdl').write_text('text: changed elsewhere\n')
    with pytest.raises(FileError) as caught:
        store.write('a.pdl', 'text: mine\n', opened)
    assert caught.value.status == 409
    new = store.write('a.pdl', 'text: mine\n', version_of(store.read('a.pdl')))
    assert new == version_of('text: mine\n')


def test_a_new_file_does_not_replace_an_existing_one(root):
    with pytest.raises(FileError) as caught:
        FileStore(root).write('a.pdl', 'text: x\n')
    assert caught.value.status == 409


def test_writes_keep_permissions_and_leave_no_temporary_files(root):
    os.chmod(root / 'a.pdl', 0o640)
    store = FileStore(root)
    store.write('a.pdl', 'text: x\n', version_of(store.read('a.pdl')))
    store.write('sub/new.pdl', 'text: y\n')
    assert stat.S_IMODE((root / 'a.pdl').stat().st_mode) == 0o640
    assert not list(root.rglob('*.tmp'))


@pytest.mark.parametrize(
    ('name', 'status'), [('missing.pdl', 404), ('big.pdl', 413), ('binary.pdl', 422)]
)
def test_unreadable_files(root, name, status):
    (root / 'big.pdl').write_bytes(b'#' * (MAX_FILE_BYTES + 1))
    (root / 'binary.pdl').write_bytes(b'\xff\xfe')
    with pytest.raises(FileError) as caught:
        FileStore(root).read(name)
    assert caught.value.status == status
