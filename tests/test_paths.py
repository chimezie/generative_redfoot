'''
`contained_path`: a path is resolved and must be inside an allowed root before a file is opened.

Each test builds a small tree under pytest's `tmp_path`: a `root` directory holding `inside.txt`, and an `outside.txt`
beside it.
'''

import logging
import os
from pathlib import Path

import pytest

from generative_redfoot.paths import contained_path
from generative_redfoot.service_utils import ClientInputError


@pytest.fixture
def tree(tmp_path):
    '''`root/` with `inside.txt`, and `outside.txt` next to `root/`'''
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'inside.txt').write_text('in')
    (tmp_path / 'outside.txt').write_text('out')
    return root


def test_a_relative_path_inside_the_root_resolves(tree):
    assert contained_path('inside.txt', [tree]) == (tree / 'inside.txt').resolve()


def test_an_absolute_path_inside_the_root_resolves(tree):
    assert contained_path(str(tree / 'inside.txt'), [tree]) == (tree / 'inside.txt').resolve()


def test_a_path_like_value_is_accepted(tree):
    assert contained_path(Path('inside.txt'), [tree]) == (tree / 'inside.txt').resolve()


@pytest.mark.parametrize('value', [3, b'inside.txt', None, ['inside.txt'], ''])
def test_values_that_are_not_paths_are_refused(tree, value):
    '''File descriptors (ints), byte paths, None, lists and the empty string are all refused'''
    with pytest.raises(ValueError):  # noqa: PT011
        contained_path(value, [tree])


def test_a_nul_byte_is_a_client_error(tree):
    with pytest.raises(ClientInputError):
        contained_path('inside.txt\x00.png', [tree])


@pytest.mark.parametrize('requested', ['../outside.txt', 'sub/../../outside.txt'])
def test_relative_escapes_are_refused_without_naming_the_path(tree, requested):
    with pytest.raises(ValueError) as caught:
        contained_path(requested, [tree])
    assert 'outside' in str(caught.value)  # the message says why: "outside the allowed directories"
    assert requested not in str(caught.value) and str(tree) not in str(caught.value)


def test_an_absolute_path_outside_is_refused(tree):
    with pytest.raises(ValueError, match='outside the allowed directories'):
        contained_path(str(tree.parent / 'outside.txt'), [tree])


def test_a_missing_path_outside_is_refused_without_naming_it(tree):
    '''A missing file outside the root is refused as outside, not reported as missing (which would name it)'''
    with pytest.raises(ValueError, match='outside the allowed directories'):
        contained_path('../nope.txt', [tree])


def test_a_symlink_pointing_out_of_the_root_is_refused(tree):
    (tree / 'link.txt').symlink_to(tree.parent / 'outside.txt')
    with pytest.raises(ValueError, match='outside the allowed directories'):
        contained_path('link.txt', [tree])


def test_a_symlink_staying_inside_the_root_resolves_to_its_target(tree):
    (tree / 'link.txt').symlink_to(tree / 'inside.txt')
    assert contained_path('link.txt', [tree]) == (tree / 'inside.txt').resolve()


def test_a_symlinked_root_still_matches(tree, tmp_path):
    alias = tmp_path / 'alias'
    alias.symlink_to(tree, target_is_directory=True)
    assert contained_path('inside.txt', [alias]) == (tree / 'inside.txt').resolve()


def test_a_missing_file_inside_the_root_is_named(tree):
    with pytest.raises(FileNotFoundError) as caught:
        contained_path('missing.txt', [tree], what='read file')
    assert str(caught.value) == f'read file does not exist: {(tree / "missing.txt").resolve()}'


def test_a_path_inside_any_root_is_accepted_and_relative_paths_use_the_first(tree, tmp_path):
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'shared.txt').write_text('x')
    assert contained_path(str(other / 'shared.txt'), [tree, other]) == (other / 'shared.txt').resolve()
    with pytest.raises(FileNotFoundError):
        contained_path('shared.txt', [tree, other])  # relative to `tree`, where it does not exist


def test_no_roots_means_nothing_is_allowed(tree):
    with pytest.raises(ValueError):  # noqa: PT011
        contained_path(str(tree / 'inside.txt'), [])


def test_the_opt_out_allows_outside_paths_and_warns_without_the_path(tree, caplog):
    with caplog.at_level(logging.WARNING, logger='generative_redfoot.paths'):
        resolved = contained_path('../outside.txt', [tree], allow_any=True, what='PDF file')
    assert resolved == (tree.parent / 'outside.txt').resolve()
    assert len(caplog.records) == 1 and 'PDF file' in caplog.text
    assert 'outside.txt' not in caplog.text and os.fspath(tree) not in caplog.text


def test_the_opt_out_still_reports_a_missing_file(tree):
    with pytest.raises(FileNotFoundError, match='does not exist'):
        contained_path('../nope.txt', [tree], allow_any=True)
