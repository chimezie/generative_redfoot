'''
Service limits as configured in a PDL `server` section, and the expression output cap at ordinary sizes.

The limits' effect on requests is covered in test_security_limits.py; these tests cover reading the configuration and
values that look large without widening anything.
'''

import pytest

from generative_redfoot.expressions import evaluate
from generative_redfoot.limits import DeadlineExceededError, Limits, RequestBudget


def test_a_server_section_without_limits_gets_every_default():
    assert Limits.from_server({'port': 8000}) == Limits()


def test_configured_limits_replace_the_defaults():
    limits = Limits.from_server({'max_tokens': 100, 'request_timeout_seconds': 2.5})
    assert (limits.max_tokens, limits.request_timeout_seconds) == (100, 2.5)
    assert limits.max_pdf_pages == Limits().max_pdf_pages


@pytest.mark.parametrize(
    ('key', 'value'),
    [('max_tokens', 0), ('max_tokens', -5), ('max_tokens', 1.5), ('max_tokens', '100'), ('max_tokens', True),
     ('request_timeout_seconds', 0), ('max_pdf_pages', None)],
)
def test_a_limit_that_is_not_a_positive_number_is_refused(key, value):
    '''Whole numbers for every limit but the timeout, which may be fractional; never zero, negative or a string'''
    with pytest.raises(ValueError, match=key):
        Limits.from_server({key: value})


def test_the_budget_refuses_iterations_past_the_limit():
    budget = RequestBudget(Limits(max_repeat_iterations=2))
    budget.count_iteration()
    budget.count_iteration()
    with pytest.raises(ValueError, match='max_repeat_iterations'):
        budget.count_iteration()


def test_the_budget_refuses_work_after_the_deadline():
    budget = RequestBudget(Limits(request_timeout_seconds=1))
    budget.deadline -= 2  # as if two seconds had passed
    with pytest.raises(DeadlineExceededError):
        budget.check_deadline()


@pytest.mark.parametrize(
    ('expression', 'expected'),
    [
        ("${ '{} {}'.format(name, phone) }", 'Ada 5551234567'),  # a large number as a value, not a width
        ("${ 'call %d' % phone }", 'call 5551234567'),
        ("${ 'call 5551234567 now' }", 'call 5551234567 now'),
        ('${ [0] * 3 }', [0, 0, 0]),
    ],
)
def test_large_numbers_that_widen_nothing_are_accepted(expression, expected):
    assert evaluate(expression, {'name': 'Ada', 'phone': 5551234567}) == expected
