'''Tests for loading block classes from the command line with --extension.'''

from click.testing import CliRunner

from generative_redfoot.cli import main
from generative_redfoot.generation import InMemoryBackend

PLUGIN_BLOCKS = '''\
from generative_redfoot.object_pdl_model import PDLObject, PDLStructuredBlock


class Shout(PDLObject, PDLStructuredBlock):
    TRIGGER_KEYS = frozenset({'shout'})

    def __init__(self, item, program):
        self.program = program
        self.text = item['shout']
        self._get_common_attributes(item)

    def execute(self, context, verbose=False):
        result = str(self.text).upper()
        self._handle_execution_contribution(result, context)
        return result


BLOCKS = [Shout]
'''

PLUGIN_REGISTER = '''\
from generative_redfoot.object_pdl_model import PDLObject, PDLStructuredBlock


class Shout(PDLObject, PDLStructuredBlock):
    TRIGGER_KEYS = frozenset({'shout'})

    def __init__(self, item, program):
        self.program = program
        self.text = item['shout']
        self._get_common_attributes(item)

    def execute(self, context, verbose=False):
        result = str(self.text).upper()
        self._handle_execution_contribution(result, context)
        return result


def register(dispatcher):
    dispatcher.register(Shout)
'''

PLUGIN_CONFLICT = '''\
from generative_redfoot.object_pdl_model import PDLModel


class ConflictModel(PDLModel):
    pass


BLOCKS = [ConflictModel]
'''

PDL = '''description: t
text:
- shout: hi
'''


def run_cli(monkeypatch, args):
    monkeypatch.setattr('generative_redfoot.cli.MLXBackend', lambda **kwargs: InMemoryBackend(['A', 'B']))
    return CliRunner().invoke(main, args)


def assert_extension_error(result, value):
    assert result.exit_code == 1, result.output
    assert f'Error: extension {value}:' in result.output
    assert 'Traceback' not in result.output


def test_extension_py_file_with_blocks(tmp_path, monkeypatch):
    (tmp_path / 'plugin.py').write_text(PLUGIN_BLOCKS)
    (tmp_path / 'shout.pdl').write_text(PDL)
    monkeypatch.chdir(tmp_path)  # a .py extension resolves relative to the current directory

    result = run_cli(monkeypatch, ['--extension', 'plugin.py', 'shout.pdl'])

    assert result.exit_code == 0, result.output
    assert 'HI' in result.output


def test_extension_with_register_hook(tmp_path, monkeypatch):
    plugin = tmp_path / 'registered_plugin.py'
    plugin.write_text(PLUGIN_REGISTER)
    pdl = tmp_path / 'shout.pdl'
    pdl.write_text(PDL)

    result = run_cli(monkeypatch, ['--extension', str(plugin), str(pdl)])

    assert result.exit_code == 0, result.output
    assert 'HI' in result.output


def test_without_extension_the_block_is_unknown(tmp_path, monkeypatch):
    pdl = tmp_path / 'shout.pdl'
    pdl.write_text(PDL)

    result = run_cli(monkeypatch, [str(pdl)])

    assert result.exit_code == 1
    assert 'Unknown block type' in result.output
    assert 'Traceback' not in result.output


def test_missing_extension_file_is_a_clean_error(tmp_path, monkeypatch):
    pdl = tmp_path / 'shout.pdl'
    pdl.write_text(PDL)
    missing = tmp_path / 'does_not_exist.py'

    result = run_cli(monkeypatch, ['--extension', str(missing), str(pdl)])

    assert_extension_error(result, str(missing))


def test_unimportable_extension_module_is_a_clean_error(tmp_path, monkeypatch):
    pdl = tmp_path / 'shout.pdl'
    pdl.write_text(PDL)
    missing_module = 'generative_redfoot_missing_extension_module_for_tests'

    result = run_cli(monkeypatch, ['--extension', missing_module, str(pdl)])

    assert_extension_error(result, missing_module)


def test_extension_without_a_hook_is_a_clean_error(tmp_path, monkeypatch):
    plugin = tmp_path / 'empty_plugin.py'
    plugin.write_text('VALUE = 1\n')
    pdl = tmp_path / 'shout.pdl'
    pdl.write_text(PDL)

    result = run_cli(monkeypatch, ['--extension', str(plugin), str(pdl)])

    assert_extension_error(result, str(plugin))
    assert 'register(dispatcher)' in result.output
    assert 'BLOCKS' in result.output


def test_extension_conflict_names_the_conflict(tmp_path, monkeypatch):
    plugin = tmp_path / 'conflict_plugin.py'
    plugin.write_text(PLUGIN_CONFLICT)
    pdl = tmp_path / 'shout.pdl'
    pdl.write_text(PDL)

    result = run_cli(monkeypatch, ['--extension', str(plugin), str(pdl)])

    assert_extension_error(result, str(plugin))
    assert 'ConflictModel' in result.output
    assert 'MLXModelEvaluation' in result.output
    assert 'model' in result.output


PLUGIN_DATACLASS = '''\
from __future__ import annotations

from dataclasses import dataclass

from generative_redfoot.object_pdl_model import PDLObject, PDLStructuredBlock


@dataclass
class Settings:
    loud: bool = True


class Shout(PDLObject, PDLStructuredBlock):
    TRIGGER_KEYS = frozenset({'shout'})

    def __init__(self, item, program):
        self.program = program
        self.text = item['shout']
        self.settings = Settings()
        self._get_common_attributes(item)

    def execute(self, context, verbose=False):
        result = str(self.text).upper()
        self._handle_execution_contribution(result, context)
        return result


BLOCKS = [Shout]
'''

PLUGIN_WITH_SIBLING = '''\
from sibling_helper import shout_text

from generative_redfoot.object_pdl_model import PDLObject, PDLStructuredBlock


class Shout(PDLObject, PDLStructuredBlock):
    TRIGGER_KEYS = frozenset({'shout'})

    def __init__(self, item, program):
        self.program = program
        self.text = item['shout']
        self._get_common_attributes(item)

    def execute(self, context, verbose=False):
        result = shout_text(self.text)
        self._handle_execution_contribution(result, context)
        return result


BLOCKS = [Shout]
'''


def test_extension_can_use_dataclasses_with_postponed_annotations(tmp_path, monkeypatch):
    plugin = tmp_path / 'dataclass_plugin.py'
    plugin.write_text(PLUGIN_DATACLASS)
    pdl = tmp_path / 'shout.pdl'
    pdl.write_text(PDL)

    result = run_cli(monkeypatch, ['--extension', str(plugin), str(pdl)])

    assert result.exit_code == 0, result.output
    assert 'HI' in result.output


def test_extension_can_import_modules_beside_it(tmp_path, monkeypatch):
    (tmp_path / 'sibling_helper.py').write_text('def shout_text(text):\n    return str(text).upper()\n')
    plugin = tmp_path / 'two_file_plugin.py'
    plugin.write_text(PLUGIN_WITH_SIBLING)
    pdl = tmp_path / 'shout.pdl'
    pdl.write_text(PDL)

    result = run_cli(monkeypatch, ['--extension', str(plugin), str(pdl)])

    assert result.exit_code == 0, result.output
    assert 'HI' in result.output
