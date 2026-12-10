# A custom block: `critique_model`

Shows how to add your own block type to the PDL language without changing Generative Redfoot.  The new block,
`critique_model`, answers the conversation so far, asks the same model to critique that answer, and revises it
(`revisions` times).  Only the final answer is contributed.

```yaml
- critique_model: mlx-community/Llama-3.2-3B-Instruct-4bit
  revisions: 1
  critique_prompts: critique.loom.toml   # optional: the critique request lives in a WordLoom file
  defs:
    criteria: arithmetic and missing items  # fills the {criteria} marker in the loom item
  parameters: {max_tokens: 300}
```

Two diagrams in the main README follow this example end to end
([How an extension runs](../../README.md#how-an-extension-runs)): how `plugin.py` is registered and `critique.pdl`
parsed, and how the block executes.

<img src="../../docs/extension_registration.svg" alt="How plugin.py is registered and critique.pdl is parsed into a program with a SelfCritiqueModel block."/>

<img src="../../docs/extension_execution.svg" alt="How the critique_model block executes: evaluate inputs, build the critique request, answer, critique and revise, contribute the final answer."/>

## The critique prompt lives in WordLoom

`prompts/critique.loom.toml` holds the critique request as the item `critique_request`, with a `{criteria}` marker.
The block loads it with `prompts.load` (a bare file name means `./prompts/`, so run from this directory) and renders it
with `WorldLoomRead.get_loom_entry`, the same helper `read_from_wordloom` uses, which fills markers from the context.
Here the block's own `defs` supplies `criteria`; a `-v criteria "..."` variable would do as well.  Without
`critique_prompts` the block uses a built-in sentence.  `critique_item` picks a different item name.  A missing file,
item or marker variable is reported before any generation.

## The moving parts (`plugin.py`)

| Part | What it does |
|---|---|
| `TRIGGER_KEYS` (or `MODEL_KEY`) | The key(s) that identify the block's mapping.  This model subclass sets `MODEL_KEY = 'critique_model'`, so the inherited default triggers on `critique_model`. |
| `KEYS` | The extra keys the block accepts, on top of the inherited model keys and the common keys.  Declare them on your class: a misspelled key such as `revison:` then fails before the block is built.  A subclass of a checked block is checked against its inherited keys. |
| `BLOCKS` / `register` | `BLOCKS = [SelfCritiqueModel]` lists the classes the extension adds; a `register(dispatcher)` function is the alternative.  `--extension` applies either. |
| `--extension` | `generative_redfoot --extension plugin.py critique.pdl` loads the file and registers its blocks before the program is built. |
| `EDITOR` (optional) | Plain data telling `redfoot-editor` how to draw the block: title, colour, and a label and kind per key.  The interpreter ignores it.  See [Showing an extension in the editor](../../README.md#showing-an-extension-in-the-editor). |

The block subclasses the built-in `model` block, so model loading, caches and sampling parameters are inherited; it
only changes which key names the model (`MODEL_KEY`) and what `execute` does.  It needs no hand-written
`dispatch_check`.

## Run it

Apple Silicon, `generative_redfoot` installed:

```bash
cd examples/custom_block
generative_redfoot --extension plugin.py critique.pdl
generative_redfoot --extension plugin.py --verbose critique.pdl
```

To see and edit it as blocks (any OS, no model is run):

```bash
redfoot-editor --root . --extension plugin.py
```

## How `--extension` works

`--extension MODULE` is repeatable.  A value ending in `.py` is loaded from the current directory (or as given), and the file can
import modules beside it; any other value is an importable module name, looked up on `sys.path` (not the current
directory), so write `plugin.py`, not `plugin`.  The module may define a callable `register(dispatcher)` or a `BLOCKS`
iterable of block classes.  The dispatcher is built with the built-in blocks first, then each extension is applied in
the order given, before the PDL program is built.  There is no automatic discovery: the plugin is Python code the
operator chooses to run with `--extension`; nothing is loaded from a PDL file or an installed package by itself.
