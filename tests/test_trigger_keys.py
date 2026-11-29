'''Tests for TRIGGER_KEYS, the default dispatch_check, and inherited key checking.'''

import pytest

from generative_redfoot.cli import make_dispatcher
from generative_redfoot.extensions.loom import WorldLoomRead
from generative_redfoot.extensions.mlx import CachePrep, MLXAPSModel, MLXModelEvaluation
from generative_redfoot.object_pdl_model import (
    ParseDispatcher,
    PDFRead,
    PDLModel,
    PDLObject,
    PDLRead,
    PDLRepeat,
    PDLStructuredBlock,
    PDLText,
)


class SizedThing(PDLObject, PDLStructuredBlock):
    '''A block whose constructor would raise KeyError if its keys were not checked first'''

    TRIGGER_KEYS = frozenset({'thing'})
    KEYS = frozenset({'size'})

    def __init__(self, item, program):
        self.program = program
        self.size = item['size']  # a KeyError when construction happens before validation
        self._get_common_attributes(item)

    def execute(self, context, verbose=False):
        return self.size


def test_model_key_only_subclass_builds_itself_and_inherits_keys():
    class MyModel(MLXModelEvaluation):
        MODEL_KEY = 'my_model'

    dispatcher = ParseDispatcher()
    dispatcher.DISPATCH_RESOLUTION_ORDER = [MyModel, *ParseDispatcher.DISPATCH_RESOLUTION_ORDER]

    block = dispatcher.build({'my_model': 'x'}, None)
    assert type(block) is MyModel  # default dispatch_check uses cls, so the subclass builds itself

    assert type(dispatcher.build({'my_model': 'x', 'parameters': {}}, None)) is MyModel  # inherited KEYS

    with pytest.raises(ValueError, match="did you mean 'parameters'"):
        dispatcher.build({'my_model': 'x', 'paramters': {}}, None)


def test_trigger_keys_validate_before_constructing():
    dispatcher = ParseDispatcher()
    dispatcher.DISPATCH_RESOLUTION_ORDER = [SizedThing]

    with pytest.raises(ValueError, match="did you mean 'size'"):
        dispatcher.build({'thing': 1, 'sise': 2}, None)  # would be a KeyError if construction came first


def test_trigger_keys_accept_common_keys():
    dispatcher = ParseDispatcher()
    dispatcher.DISPATCH_RESOLUTION_ORDER = [SizedThing]

    block = dispatcher.build({'thing': 1, 'size': 2, 'def': 't', 'contribute': []}, None)

    assert block.size == 2
    assert block.var_def == 't'
    assert block.contribute == []


def test_unclaimed_mapping_builds_none_and_handle_raises():
    dispatcher = make_dispatcher()
    item = {'nothing_claims_this': 1}

    assert dispatcher.build(item, None) is None
    with pytest.raises(ValueError, match='Unknown block type'):
        dispatcher.handle(item, None)


def test_builtin_blocks_have_no_hand_written_dispatch_check():
    builtin_blocks = [
        PDLText,
        PDLRead,
        PDLRepeat,
        PDLModel,
        PDFRead,
        WorldLoomRead,
        CachePrep,
        MLXModelEvaluation,
        MLXAPSModel,
    ]
    for klass in builtin_blocks:
        assert 'dispatch_check' not in klass.__dict__, klass.__name__
