'''Keep the programs in examples/ loading and preparing their caches (models are faked; no mlx or OCR needed).'''

from pathlib import Path

import pytest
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


README = Path(__file__).parent.parent / 'README.md'


def readme_chain_example():
    '''The YAML program and WordLoom file that follow the annotated complex_pdl.png image in the README'''
    import re  # noqa: PLC0415

    text = README.read_text()
    after_image = text[text.index('complex_pdl.png') :]
    pdl = re.search(r'```yaml\n(.*?)```', after_image, re.DOTALL).group(1)
    loom = re.search(r'```toml\n(.*?)```', after_image, re.DOTALL).group(1)
    return pdl, loom


class FakeNltk:
    '''Stands in for nltk (the gemma_aps extra): one sentence per text'''

    class tokenize:  # noqa: N801 (mirrors nltk.tokenize)
        @staticmethod
        def sent_tokenize(text):
            return [text]


def test_readme_chain_example_runs_as_described(tmp_path, monkeypatch):
    pdl, loom = readme_chain_example()
    (tmp_path / 'prompts').mkdir()
    (tmp_path / 'prompts' / 'chain.loom.toml').write_text(loom)  # a bare loom name resolves under ./prompts/
    (tmp_path / 'notes.txt').write_text('The document.')
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(prompts.ROOT_ENV, raising=False)
    monkeypatch.setattr('generative_redfoot.extensions.mlx._ensure_nltk_data', lambda: FakeNltk)
    backend = InMemoryBackend(['ANSWER', 'PROPOSITIONS', 'SUMMARY'])
    ctx = {'context_file': 'notes.txt'}

    program = make_program(
        yaml.safe_load(pdl), make_dispatcher(), backend, GenerationDefaults(), {}, ctx, base_dir=tmp_path
    )
    result = program.execute()

    first, aps, last = (bytes(call['tokens']).decode() for call in backend.calls)
    assert '<|system|>You are a careful assistant' in first
    assert 'The document.' in first and 'List the main points' in first
    assert aps.startswith('<|user|><s> ANSWER </s>')  # role: user hands the first answer to the APS model
    assert 'You are a careful assistant' in last and 'The document.' in last
    assert 'Summarize the document above' in last
    assert 'ANSWER' not in last and 'PROPOSITIONS' not in last  # the APS block consumed the context
    assert result.endswith('SUMMARY')


def test_custom_block_example_refuses_a_loom_outside_its_directory(tmp_path):
    '''
    The example's `critique_prompts` file follows the same containment rules as `read_from_wordloom`: a loom outside
    the program's directory and the prompts directory is refused before any generation.

    Args:
        tmp_path: pytest fixture; holds `program/` (the base_dir) and an `outside.loom.toml` beside it.
    '''
    plugin = load_plugin()
    (tmp_path / 'program').mkdir()
    outside = tmp_path / 'outside.loom.toml'
    outside.write_text('lang = "en"\n\n[critique_request]\n_ = "outside text"\n', encoding='utf-8')
    pdl = (EXAMPLES / 'custom_block' / 'critique.pdl').read_text().replace(
        'critique_prompts: critique.loom.toml', f'critique_prompts: {outside}'
    )
    program = custom_block_program(InMemoryBackend(['answer', 'revised']), plugin, pdl)
    program.base_dir = tmp_path / 'program'

    with pytest.raises(ValueError, match='outside the allowed directories'):
        program.execute()
    assert program.backend.calls == []
