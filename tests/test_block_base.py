'''Tests for the PDLBlock base class and its run(), children() and role handling.'''

import pytest
import yaml

from generative_redfoot.cli import make_dispatcher, make_program
from generative_redfoot.generation import GenerationDefaults, InMemoryBackend
from generative_redfoot.object_pdl_model import PDLBlock


class Upper(PDLBlock):
    '''A block written with run() instead of execute()'''

    TRIGGER_KEYS = frozenset({'upper'})

    def __init__(self, item, program):
        super().__init__(item, program)
        self.value = item['upper']

    def run(self, context, verbose=False):
        return str(self.value).upper()


class ReadsDef(PDLBlock):
    '''Proves block-level defs are evaluated before run()'''

    TRIGGER_KEYS = frozenset({'reads_def'})

    def run(self, context, verbose=False):
        return context['x']


class Container(PDLBlock):
    '''A block with one nested block, exposed through children()'''

    TRIGGER_KEYS = frozenset({'container'})

    def __init__(self, item, program):
        super().__init__(item, program)
        self.child = program.dispatcher.handle(item['container'], program)

    def children(self):
        return [self.child]

    def run(self, context, verbose=False):
        return self.child.execute(context, verbose=verbose)


class Incomplete(PDLBlock):
    '''Defines neither run() nor execute()'''

    TRIGGER_KEYS = frozenset({'incomplete'})


def program_from(pdl, *blocks):
    dispatcher = make_dispatcher()
    for block in blocks:
        dispatcher.register(block)
    return make_program(
        yaml.safe_load(pdl), dispatcher, InMemoryBackend(['A']), GenerationDefaults(), {},
    )


def test_run_result_binds_def_and_contributes_a_user_message():
    program = program_from(
        '''
description: t
text:
- upper: abc
  def: u
''',
        Upper,
    )

    assert program.execute() == 'ABC'
    assert program.evaluation_environment['u'] == 'ABC'
    assert program.evaluation_environment['_'] == [{'role': 'user', 'content': 'ABC'}]


def test_empty_contribute_still_binds_def():
    program = program_from(
        '''
description: t
text:
- upper: abc
  def: u
  contribute: []
''',
        Upper,
    )

    program.execute()

    assert program.evaluation_environment['u'] == 'ABC'
    assert '_' not in program.evaluation_environment


def test_defs_run_before_run():
    program = program_from(
        '''
description: t
text:
- reads_def: true
  defs:
    x: hi
''',
        ReadsDef,
    )

    assert program.execute() == 'hi'


def test_children_inherit_the_container_role():
    program = program_from(
        '''
description: t
text:
- container:
    text: nested
  role: system
''',
        Container,
    )

    container = program.text[0]
    assert container.role == 'system'
    assert container.child.role == 'system'


def test_child_with_an_explicit_role_keeps_it():
    program = program_from(
        '''
description: t
text:
- container:
    text: nested
    role: user
  role: system
''',
        Container,
    )

    assert program.text[0].child.role == 'user'


def test_block_without_run_raises_not_implemented():
    program = program_from(
        '''
description: t
text:
- incomplete: 1
''',
        Incomplete,
    )

    with pytest.raises(NotImplementedError):
        program.execute()
