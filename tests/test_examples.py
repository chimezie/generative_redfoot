'''Keep the programs in examples/ loading and preparing their caches (models are faked; no mlx or OCR needed).'''

from pathlib import Path

import yaml
from click.testing import CliRunner

from generative_redfoot import prompts
from generative_redfoot.cli import main, make_dispatcher, make_program, prepare_caches
from generative_redfoot.generation import GenerationDefaults, InMemoryBackend

EXAMPLES = Path(__file__).parent.parent / 'examples'


def test_pdf_service_example_builds_its_prefix_cache(tmp_path, monkeypatch):
    example = EXAMPLES / 'pdf_service'
    monkeypatch.chdir(example)  # the example is run from its own directory, so ./prompts/ holds its loom file
    monkeypatch.delenv(prompts.ROOT_ENV, raising=False)
    program_yaml = yaml.safe_load((example / 'service.pdl').read_text())
    program_yaml['cache'][0]['text'][-1]['file'] = str(tmp_path / 'cache.json')  # keep the example directory clean
    backend, ctx = InMemoryBackend(), {}

    program = make_program(program_yaml, make_dispatcher(), backend, GenerationDefaults(), {}, ctx, base_dir=example)
    lookup = prepare_caches(program, ctx, verbose=False)

    prefix = bytes(backend.prefills[0]['tokens']).decode()
    assert lookup == {'briefing_cache': str(tmp_path / 'cache.json')}
    assert prefix.endswith('Document:\n')  # cut at the {document_text} marker
    assert 'Style guidelines' in prefix  # the WordLoom file inclusion was rendered
    assert backend.prefills[0]['kv_bits'] == 4


def load_plugin():
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location('custom_block_plugin', EXAMPLES / 'custom_block' / 'plugin.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def custom_block_program(backend, plugin=None, pdl=None):
    dispatcher = make_dispatcher()
    if plugin:
        dispatcher.register(plugin.SelfCritiqueModel)
    program_yaml = yaml.safe_load(pdl or (EXAMPLES / 'custom_block' / 'critique.pdl').read_text())
    return make_program(program_yaml, dispatcher, backend, GenerationDefaults(), {}, {})


def test_custom_block_example_critiques_and_revises():
    plugin = load_plugin()
    backend = InMemoryBackend(['draft', 'final'])
    pdl = (EXAMPLES / 'custom_block' / 'critique.pdl').read_text().replace('  critique_prompts: critique.loom.toml\n', '')

    program = custom_block_program(backend, plugin, pdl)  # without a WordLoom file: the built-in critique request

    assert program.execute() == 'final'
    assert len(backend.calls) == 2
    second = bytes(backend.calls[1]['tokens']).decode()
    assert 'draft' in second  # the first answer is sent back ...
    assert plugin.CRITIQUE_REQUEST in second  # ... with the request to critique it


def test_custom_block_example_runs_as_an_extension(monkeypatch):
    monkeypatch.chdir(EXAMPLES / 'custom_block')  # `--extension plugin.py` resolves from the current directory
    monkeypatch.delenv(prompts.ROOT_ENV, raising=False)
    monkeypatch.setattr('generative_redfoot.cli.MLXBackend', lambda **kwargs: InMemoryBackend(['draft', 'final']))

    result = CliRunner().invoke(main, ['--extension', 'plugin.py', 'critique.pdl'])

    assert result.exit_code == 0, result.output
    assert 'final' in result.output


def test_custom_block_example_checks_its_keys_and_needs_registering():
    import pytest  # noqa: PLC0415

    plugin = load_plugin()
    typo = (EXAMPLES / 'custom_block' / 'critique.pdl').read_text().replace('revisions', 'revison')
    with pytest.raises(ValueError, match="did you mean 'revisions'"):
        custom_block_program(InMemoryBackend(), plugin, typo)
    with pytest.raises(ValueError, match='Unknown block type'):  # the stock dispatcher does not know the block
        custom_block_program(InMemoryBackend())


def test_custom_block_example_reads_the_critique_request_from_wordloom(monkeypatch):
    import pytest  # noqa: PLC0415

    plugin = load_plugin()
    monkeypatch.chdir(EXAMPLES / 'custom_block')  # the bare loom file name resolves to ./prompts/
    monkeypatch.delenv(prompts.ROOT_ENV, raising=False)
    backend = InMemoryBackend(['draft', 'final'])

    assert custom_block_program(backend, plugin).execute() == 'final'
    second = bytes(backend.calls[1]['tokens']).decode()
    assert 'Look specifically at: arithmetic, the range of numbers asked about, and missing items' in second
    assert plugin.CRITIQUE_REQUEST not in second

    pdl = (EXAMPLES / 'custom_block' / 'critique.pdl').read_text().replace('critique_request', 'nope')
    pdl = pdl.replace('revisions: 1', 'revisions: 1\n  critique_item: nope')
    backend = InMemoryBackend(['draft', 'final'])
    with pytest.raises(KeyError, match='nope'):
        custom_block_program(backend, plugin, pdl).execute()
    assert backend.calls == []  # the bad prompt is caught before any generation
