'''Helpers for the editor tests: building workspace blocks by hand, as the browser would save them.'''

from generative_redfoot.cli import make_dispatcher
from generative_redfoot.editor.convert import workspace_to_program, yaml_to_workspace


def block(block_type, block_id='', fields=None, **stacks):
    '''A newly created block (no extraState); each keyword argument is the list of blocks in a statement input'''
    result = {'type': block_type, 'id': block_id or block_type, 'fields': fields or {}, 'inputs': {}}
    for name, children in stacks.items():
        for first, second in zip(children, children[1:], strict=False):
            first['next'] = {'block': second}
        if children:
            result['inputs'][name] = {'block': children[0]}
    return result


def literal(text, block_id=''):
    return block('pdl_literal', block_id or f'literal-{text}', {'value': text})


def workspace(*top_blocks):
    return {'blocks': {'languageVersion': 0, 'blocks': list(top_blocks)}}


def program_of(yaml_text, dispatcher=None):
    '''The program read back from the workspace made out of `yaml_text`'''
    dispatcher = dispatcher or make_dispatcher()
    return workspace_to_program(yaml_to_workspace(yaml_text, dispatcher), dispatcher)
