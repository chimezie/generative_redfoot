'''The `redfoot-editor` command wires its options into the app (the server itself is not started).'''

from pathlib import Path

import pytest
from click.testing import CliRunner

from generative_redfoot.editor import cli

PLUGIN = Path(__file__).parent.parent / 'examples' / 'custom_block' / 'plugin.py'


@pytest.fixture
def served(monkeypatch):
    calls = {}
    monkeypatch.setattr(cli, 'build_editor_app', lambda *args: calls.update(app=args))
    monkeypatch.setattr(cli.uvicorn, 'run', lambda app, **kwargs: calls.update(run=kwargs))
    return calls


def test_defaults_to_the_loopback_address_and_loads_extensions(tmp_path, served):
    result = CliRunner().invoke(cli.main, ['--root', str(tmp_path), '--extension', str(PLUGIN)])
    assert result.exit_code == 0, result.output
    root, dispatcher, allowed_hosts = served['app']
    assert root == tmp_path.resolve()
    assert 'SelfCritiqueModel' in [klass.__name__ for klass in dispatcher.DISPATCH_RESOLUTION_ORDER]
    assert allowed_hosts == cli.LOCAL_HOSTS
    assert served['run']['host'] == '127.0.0.1'


def test_a_root_from_the_environment_that_is_not_a_directory_stops_the_editor(tmp_path, monkeypatch, served):
    monkeypatch.setenv(cli.ROOT_ENV, str(tmp_path / 'missing'))
    result = CliRunner().invoke(cli.main, [])
    assert result.exit_code == 1
    assert cli.ROOT_ENV in result.output and 'Traceback' not in result.output
    assert 'app' not in served


def test_exposing_the_editor_warns(tmp_path, served):
    result = CliRunner().invoke(cli.main, ['--root', str(tmp_path), '--host', '0.0.0.0'])  # noqa: S104 (never actually bound)
    assert result.exit_code == 0, result.output
    assert 'WARNING' in result.output
    assert served['app'][2] is None


def test_a_malformed_editor_declaration_stops_the_editor(tmp_path, monkeypatch):
    plugin = tmp_path / 'bad_plugin.py'
    plugin.write_text(
        'from generative_redfoot.extension_api import PDLBlock\n\n\n'
        'class Bad(PDLBlock):\n'
        "    TRIGGER_KEYS = frozenset({'bad'})\n"
        "    EDITOR = {'colour': 'red'}\n\n\n"
        'BLOCKS = [Bad]\n'
    )
    monkeypatch.setattr(cli.uvicorn, 'run', lambda app, **kwargs: pytest.fail('the server must not start'))
    result = CliRunner().invoke(cli.main, ['--root', str(tmp_path), '--extension', str(plugin)])
    assert result.exit_code == 1
    assert 'Bad.EDITOR' in result.output and 'colour' in result.output
    assert 'Traceback' not in result.output
