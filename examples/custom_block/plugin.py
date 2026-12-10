'''
A custom PDL block, `critique_model`, added to Generative Redfoot without changing the library.

A block is a class with:

- `MODEL_KEY` (or `TRIGGER_KEYS`): the key(s) that identify its mapping (here `critique_model`);
- `KEYS`: the extra keys the block accepts, on top of the inherited model keys and the common keys;
- `execute(context, verbose)` (or `run(...)` with `PDLBlock`): does the work and contributes the result.
- `EDITOR` (optional): plain data telling `redfoot-editor` how to draw the block.  The interpreter ignores it.

`BLOCKS = [SelfCritiqueModel]` tells `--extension` which classes to register.
'''

from generative_redfoot.expressions import evaluate
from generative_redfoot.extensions.loom import WorldLoomRead, load_item
from generative_redfoot.extensions.mlx import MLXModelEvaluation

CRITIQUE_REQUEST = (
    'Critique your previous answer: list any mistakes, omissions or unsupported claims.  '
    'Then give a corrected, final answer.'
)


class SelfCritiqueModel(MLXModelEvaluation):
    '''
    `critique_model: <model>` answers the accumulated context, then asks the same model to critique that answer and
    revise it, `revisions` times (default 1).  Only the final answer is contributed.  Everything else (model loading,
    caches, sampling parameters) is inherited from the built-in `model` block.

    The critique request is a built-in sentence unless `critique_prompts` names a WordLoom file; the item called
    `critique_item` (default `critique_request`) is then rendered, filling its markers from the context (so a block's
    `defs` or a `-v` variable can feed it).
    '''

    MODEL_KEY = 'critique_model'  # the key that names the model, instead of `model`
    KEYS = frozenset({'revisions', 'critique_prompts', 'critique_item'})  # extra keys; the rest are inherited
    EDITOR = {  # how redfoot-editor draws the block; keys are listed in the order they appear on it
        'title': 'self-critique model',
        'colour': 290,
        'tooltip': 'Answers, then critiques and revises its own answer',
        'keys': {
            'critique_model': {'label': 'model'},
            'revisions': {'kind': 'value', 'prominent': True},  # a number or a ${ ... } expression
            'critique_prompts': {'kind': 'line', 'label': 'prompts file', 'prominent': True},
            'critique_item': {'kind': 'line', 'label': 'prompt item'},
        },
    }

    def __init__(self, content, program):
        super().__init__(content, program)
        self.revisions = content.get('revisions', 1)
        self.critique_prompts = content.get('critique_prompts')
        self.critique_item = content.get('critique_item', 'critique_request')

    def __repr__(self):
        return f'SelfCritiqueModel({self.model}, revisions={self.revisions} [{self.descriptive_text()}])'

    def critique_request(self, context: dict) -> str:
        '''The text that asks for the critique: from the WordLoom file when one is named'''
        if not self.critique_prompts:
            return CRITIQUE_REQUEST
        loom_file = evaluate(self.critique_prompts, context)
        # Same path rules as read_from_wordloom: a bare file name means prompts/<name>, and the file must be inside
        # the program's directory or the prompts directory
        entry = load_item(self.program, loom_file, self.critique_item)
        return WorldLoomRead.get_loom_entry(entry, context, self.critique_item)  # fills the markers from the context

    def execute(self, context: dict, verbose: bool = False):
        self._execute_defs(context, verbose)
        parameters = evaluate(self.parameters, context)
        revisions = evaluate(self.revisions, context)
        if not isinstance(revisions, int) or isinstance(revisions, bool) or revisions < 0:
            raise ValueError(f'revisions must be a non-negative integer, got {revisions!r}')
        if isinstance(self.input, str):
            self.add_message(context, evaluate(self.input, context), role='user')
        elif self.input:
            self.input.execute(context, verbose=verbose)
        messages = list(context.get('_') or [])
        if not messages:
            raise ValueError('No context found for model evaluation.')
        request = self.critique_request(context) if revisions else ''  # fail before generating if the prompt is bad
        answer = self.generate(messages, verbose=verbose, parameters=parameters)
        for _ in range(revisions):
            messages = [
                *messages,
                {'role': 'assistant', 'content': answer},
                {'role': 'user', 'content': request},
            ]
            answer = self.generate(messages, verbose=verbose, parameters=parameters)
        self._handle_execution_contribution(answer, context)
        if 'context' not in self.contribute:
            context['_'] = []  # like `model`: a block that does not contribute to the context consumes it
        return answer


BLOCKS = [SelfCritiqueModel]  # --extension registers these classes

