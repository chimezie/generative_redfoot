'''Tests for the public extension surface and its run_pdl helper.'''

import subprocess
import sys

import pytest

import generative_redfoot.extension_api as api
from generative_redfoot.extension_api import PDLBlock, run_pdl

REQUIRED_NAMES = {
    'PDLBlock',
    'PDLObject',
    'PDLStructuredBlock',
    'PDLModel',
    'ParseDispatcher',
    'validate_block_keys',
    'MLXModelEvaluation',
    'evaluate',
    'stringify',
    'WorldLoomRead',
    'prompts',
    'InMemoryBackend',
    'GenerationDefaults',
    'make_dispatcher',
    'make_program',
}


class Upper(PDLBlock):
    '''A block from the public surface, implemented with run()'''

    TRIGGER_KEYS = frozenset({'upper'})

    def __init__(self, item, program):
        super().__init__(item, program)
        self.value = item['upper']

    def run(self, context, verbose=False):
        return str(self.value).upper()


def test_all_exported_names_exist():
    assert REQUIRED_NAMES <= set(api.__all__)
    for name in api.__all__:
        assert hasattr(api, name), name


def test_import_does_not_import_mlx():
    code = 'import sys; import generative_redfoot.extension_api; print("mlx" in sys.modules)'

    completed = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)

    assert completed.stdout.strip() == 'False'


def test_run_pdl_with_a_pdlblock():
    run = run_pdl('description: t\ntext:\n- upper: abc\n', blocks=[Upper])

    assert run.result == 'ABC'


def test_run_pdl_with_a_model_block():
    run = run_pdl('description: t\ntext:\n- model: some/model\n  input: hi\n', responses=['hello'])

    assert run.result == 'hello'
    assert len(run.backend.calls) == 1


def test_run_pdl_reports_a_typo():
    with pytest.raises(ValueError, match="did you mean 'parameters'"):
        run_pdl('description: t\ntext:\n- model: some/model\n  paramters: {}\n')
