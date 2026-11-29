'''Tests for the ParseDispatcher registry and its conflict detection.'''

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


class UniqueThing(PDLObject, PDLStructuredBlock):
    '''A block with its own trigger key, so it conflicts with nothing built in'''

    TRIGGER_KEYS = frozenset({'unique_thing'})

    def __init__(self, item, program):
        self.program = program
        self._get_common_attributes(item)

    def execute(self, context, verbose=False):
        return None


class ReplacementModel(PDLModel):
    '''A model block that conflicts with MLXModelEvaluation on the `model` trigger'''


class NoCheck:
    '''Not a block: has no dispatch_check'''


class NotRegisteredBefore:
    '''A class that is never registered, used to test register(before=...)'''


def test_register_affects_only_that_dispatcher():
    first = ParseDispatcher()
    second = ParseDispatcher()
    default = list(ParseDispatcher.DISPATCH_RESOLUTION_ORDER)

    first.register(UniqueThing)

    assert first.DISPATCH_RESOLUTION_ORDER is not second.DISPATCH_RESOLUTION_ORDER  # separate instance lists
    assert UniqueThing in first.DISPATCH_RESOLUTION_ORDER
    assert second.DISPATCH_RESOLUTION_ORDER == default
    assert ParseDispatcher.DISPATCH_RESOLUTION_ORDER == default


def test_conflicting_trigger_raises_with_names_and_key():
    dispatcher = make_dispatcher()

    with pytest.raises(ValueError) as excinfo:
        dispatcher.register(ReplacementModel)

    message = str(excinfo.value)
    assert 'ReplacementModel' in message
    assert 'MLXModelEvaluation' in message
    assert 'model' in message


def test_override_replaces_the_conflicting_class_at_its_position():
    dispatcher = make_dispatcher()
    before = list(dispatcher.DISPATCH_RESOLUTION_ORDER)
    position = before.index(MLXModelEvaluation)

    assert dispatcher.register(ReplacementModel, override=True) is ReplacementModel

    expected = list(before)
    expected[position] = ReplacementModel
    assert dispatcher.DISPATCH_RESOLUTION_ORDER == expected
    assert type(dispatcher.build({'model': 'm'}, None)) is ReplacementModel


def test_before_places_the_class_immediately_before_a_registered_class():
    dispatcher = make_dispatcher()

    dispatcher.register(UniqueThing, before=PDLText)

    order = dispatcher.DISPATCH_RESOLUTION_ORDER
    assert order[order.index(PDLText) - 1] is UniqueThing


def test_before_requires_a_registered_class():
    dispatcher = make_dispatcher()

    with pytest.raises(ValueError, match='NotRegisteredBefore'):
        dispatcher.register(UniqueThing, before=NotRegisteredBefore)


def test_registering_twice_raises():
    dispatcher = make_dispatcher()
    dispatcher.register(UniqueThing)

    with pytest.raises(ValueError) as excinfo:
        dispatcher.register(UniqueThing)

    message = str(excinfo.value)
    assert 'UniqueThing' in message
    assert 'already' in message


def test_registering_without_dispatch_check_raises():
    dispatcher = make_dispatcher()

    with pytest.raises(ValueError, match='NoCheck'):
        dispatcher.register(NoCheck)


def test_make_dispatcher_keeps_the_previous_order():
    expected = [
        PDLRead,
        WorldLoomRead,
        PDLRepeat,
        PDLText,
        CachePrep,
        MLXModelEvaluation,
        MLXAPSModel,
        PDFRead,
    ]

    assert make_dispatcher().DISPATCH_RESOLUTION_ORDER == expected
