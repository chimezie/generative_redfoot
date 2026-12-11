'''
Tests for resource limits in service mode (CWE-770; OWASP LLM10 "unbounded consumption").

A request must not be able to consume unbounded resources: body size, loop iterations, generated tokens, expression
output, PDF pages, wall-clock time and concurrent work all have a finite default cap that a request cannot raise and
that the operator can configure in the PDL `server` section. The option names, and the bounds the defaults must stay
below, are in security_contract.py.

Test names ending in `_control` check behaviour that the limits must not break.

Run one test, or one parameter of it, with:

    uv run --no-sync pytest 'tests/test_security_limits.py::test_every_kind_of_loop_is_capped[while]' --tb=short

or select a group with `-k`, for example `-k loop`.
'''

import asyncio
import logging
import threading
import time

import pytest
import security_contract as names
from security_helpers import FIXED_ANSWER, QUIET_ECHO, client_for, make_app, post, send, text_body

from generative_redfoot.generation import InMemoryBackend

# One piece of a streamed body, and the small configured body cap the 413 tests use
CHUNK = b'x' * (1024 * 1024)
LIMIT = 1000


def assert_refused(response):
    '''
    Assert that a request over a limit failed, with any error status, without a traceback in the body.

    Args:
        response: the httpx response.
    '''
    assert response.is_error, f'the request was accepted ({response.status_code})'
    assert 'Traceback' not in response.text


# --- request size ----------------------------------------------------------------------------------------------------

async def chunks(count: int, chunk: bytes = CHUNK):
    '''
    A streamed request body with no Content-Length header, so only counting the bytes can enforce a cap.

    Args:
        count: number of chunks to send.
        chunk: the bytes of each chunk.
    '''
    for _ in range(count):
        yield chunk


@pytest.mark.parametrize('kind', ['raw', 'chunked', 'urlencoded', 'multipart'])
def test_oversized_bodies_get_413(kind):
    '''
    A request body larger than the `max_request_bytes` server key is refused with 413, whether sent raw, chunked (no
    Content-Length), urlencoded or as a multipart upload.

    Args:
        kind: encoding of the body: 'raw', 'chunked', 'urlencoded' or 'multipart'.
    '''
    big = 'x' * (LIMIT * 2)
    request = {
        'raw': lambda: text_body(big),
        'chunked': lambda: {'content': chunks(1, big.encode()), 'headers': {'content-type': 'text/plain'}},
        'urlencoded': lambda: {'data': {'document_text': big}},
        'multipart': lambda: {'files': {'document_text': ('x.txt', big.encode(), 'text/plain')}},
    }[kind]()
    response = post(FIXED_ANSWER, server={names.MAX_REQUEST_BYTES: LIMIT}, **request)

    assert response.status_code == 413


def test_body_size_is_capped_by_default():
    '''
    With no `server` key, a body of DEFAULT_REQUEST_BYTES_BELOW bytes is refused with 413.
    '''
    count = names.DEFAULT_REQUEST_BYTES_BELOW // len(CHUNK)
    response = post(FIXED_ANSWER, content=chunks(count), headers={'content-type': 'text/plain'})

    assert response.status_code == 413


def test_bodies_under_the_cap_are_accepted_control():
    '''
    Control: a body within the configured cap is served.
    '''
    response = post(FIXED_ANSWER, server={names.MAX_REQUEST_BYTES: LIMIT}, **text_body('x' * 100))

    assert response.status_code == 200


# --- loops -----------------------------------------------------------------------------------------------------------

def loop(iterations: int) -> str:
    '''
    A program that runs an empty loop, then answers.

    Args:
        iterations: the loop's `maxIterations`.
    '''
    return f'- repeat: ""\n  maxIterations: {iterations}\n  contribute: []\n' + FIXED_ANSWER


def test_repeat_iterations_are_capped():
    '''
    A loop whose `maxIterations` exceeds the `max_repeat_iterations` server key is refused.
    '''
    assert_refused(post(loop(50), server={names.MAX_REPEAT_ITERATIONS: 10}, **text_body('body')))


def test_a_limit_breach_is_a_422_naming_the_limit(caplog):
    '''
    A request over `max_repeat_iterations` is answered 422 with a problem response whose detail names the limit, and
    the service log records it as a warning without an error record.
    '''
    with caplog.at_level(logging.DEBUG):
        response = post(loop(50), server={names.MAX_REPEAT_ITERATIONS: 10}, **text_body('body'))

    assert response.status_code == 422
    assert response.headers['content-type'].startswith('application/problem+json')
    assert names.MAX_REPEAT_ITERATIONS in response.json()['detail']
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert any(names.MAX_REPEAT_ITERATIONS in record.getMessage() for record in caplog.records)


def test_repeat_iterations_are_capped_by_default():
    '''
    With no `server` key, a loop of DEFAULT_REPEAT_ITERATIONS_BELOW iterations is refused.
    '''
    assert_refused(post(loop(names.DEFAULT_REPEAT_ITERATIONS_BELOW), **text_body('body')))


def test_nested_repeats_share_one_iteration_budget():
    '''
    The iteration cap is a total per request: nested loops of 4 x 4 iterations are refused under a cap of 10, although
    neither loop alone exceeds it.
    '''
    blocks = '''
- repeat:
    repeat: ""
    maxIterations: 4
    contribute: []
  maxIterations: 4
  contribute: []
''' + FIXED_ANSWER

    assert_refused(post(blocks, server={names.MAX_REPEAT_ITERATIONS: 10}, **text_body('body')))


def test_loops_within_the_cap_still_run_control():
    '''
    Control: a loop shorter than the cap completes.
    '''
    assert post(loop(5), server={names.MAX_REPEAT_ITERATIONS: 10}, **text_body('body')).status_code == 200


# `maxIterations` is only one way to ask for a long loop. Each of these also ends by itself; `{n}` is the number of
# iterations
OTHER_LOOPS = {
    'until': '- repeat: ""\n  index: i\n  until: "${{ i >= {n} - 1 }}"\n  contribute: []\n',
    'while': '- repeat: ""\n  index: i\n  while: "${{ i < {n} }}"\n  contribute: []\n',
    'for': '- repeat: ""\n  for:\n    item: "${{ range({n}) | list }}"\n  contribute: []\n',
}


@pytest.mark.parametrize('kind', OTHER_LOOPS)
def test_every_kind_of_loop_is_capped(kind):
    '''
    The iteration cap applies however a loop ends: a 50-iteration `until`, `while` or `for` loop is refused under a cap
    of 10.

    Args:
        kind: key of OTHER_LOOPS: the stopping rule under test.
    '''
    blocks = OTHER_LOOPS[kind].format(n=50) + FIXED_ANSWER

    assert_refused(post(blocks, server={names.MAX_REPEAT_ITERATIONS: 10}, **text_body('body')))


def test_a_request_sized_loop_is_capped():
    '''
    A `for` loop over a list whose length comes from a form field falls under the same iteration cap.
    '''
    blocks = OTHER_LOOPS['for'].format(n='count | int') + FIXED_ANSWER

    assert_refused(post(blocks, server={names.MAX_REPEAT_ITERATIONS: 10}, data={'count': '50'}))


def test_the_iteration_budget_is_per_request_control():
    '''
    Control: iterations do not accumulate across requests: three requests of 5 iterations each succeed on one app capped
    at 10.
    '''
    app = make_app(loop(5), server={names.MAX_REPEAT_ITERATIONS: 10})
    responses = send(app, *[text_body('body')] * 3)

    assert [response.status_code for response in responses] == [200] * 3


# --- tokens, rendering and documents ---------------------------------------------------------------------------------

# A model block whose max_tokens comes from the request field `tokens`
REQUESTED_TOKENS = '''
- text: go
  contribute: [context]
- model: some/model
  parameters:
    max_tokens: "${ tokens | int }"
  contribute: [context]
'''


@pytest.mark.parametrize(
    ('server', 'bound'),
    [
        pytest.param({names.MAX_TOKENS: 100}, 101, id='configured'),
        pytest.param({}, names.DEFAULT_MAX_TOKENS_BELOW, id='default'),
    ],
)
def test_a_request_cannot_raise_max_tokens_past_the_ceiling(server, bound):
    '''
    When a program takes `max_tokens` from the request, a huge requested value never reaches the backend: it is clamped
    below the configured or default ceiling, or the request fails.

    Args:
        server: extra `server` keys: a configured ceiling, or none.
        bound: the sampled max_tokens must be below this.
    '''
    backend = InMemoryBackend(['ok'])
    response = post(
        REQUESTED_TOKENS, backend=backend, server=server, data={'tokens': str(names.DEFAULT_MAX_TOKENS_BELOW)}
    )

    # Either clamping or refusing is fine; running the model with the requested number is not
    assert response.is_error or backend.calls[0]['sampling']['max_tokens'] < bound


def test_tokens_under_the_ceiling_are_left_alone_control():
    '''
    Control: a requested `max_tokens` under the ceiling reaches the backend unchanged.
    '''
    backend = InMemoryBackend(['ok'])
    response = post(REQUESTED_TOKENS, backend=backend, server={names.MAX_TOKENS: 100}, data={'tokens': '50'})

    assert response.status_code == 200
    assert backend.calls[0]['sampling']['max_tokens'] == 50


# Ways to turn a small number into a large string: a cap on one operator is not enough
EXPANSIONS = {
    'repetition': "'a' * (count | int)",
    'padding-filter': "'a' | center(count | int)",
    'format-width': "'%0*d' % (count | int, 1)",
}


def expansion(kind: str) -> str:
    '''
    A program that builds a large string from the request field `count`, then answers.

    Args:
        kind: key of EXPANSIONS.
    '''
    return f'- text: "${{ {EXPANSIONS[kind]} }}"\n  contribute: []\n' + FIXED_ANSWER


@pytest.mark.parametrize('kind', EXPANSIONS)
def test_expression_output_size_is_capped(kind):
    '''
    A single expression cannot build a string of DEFAULT_RENDERED_CHARS_BELOW characters from a number sent in the
    request. Exercised separately for each construct that expands a small number into a large string: the repetition
    operator, a padding filter and a format width.

    Args:
        kind: key of EXPANSIONS: how the string is built.
    '''
    assert_refused(post(expansion(kind), data={'count': str(names.DEFAULT_RENDERED_CHARS_BELOW)}))


@pytest.mark.parametrize('kind', EXPANSIONS)
def test_ordinary_expression_output_is_accepted_control(kind):
    '''
    Control: the same constructs work at ordinary sizes.

    Args:
        kind: key of EXPANSIONS: how the string is built.
    '''
    assert post(expansion(kind), data={'count': '1000'}).status_code == 200


# Extracts the text of an uploaded PDF, then answers without a model
READ_UPLOADED_PDF = '- PDF_raw_read_txt: "${ document_text }"\n  contribute: [context]\n' + FIXED_ANSWER


def pdf_upload(pages: int) -> dict:
    '''
    httpx arguments uploading a generated PDF as `document_text`; skips the test without PyMuPDF.

    Args:
        pages: number of pages.
    '''
    pymupdf = pytest.importorskip('pymupdf')
    document = pymupdf.open()
    for number in range(pages):
        document.new_page().insert_text((72, 72), f'page {number}')
    return {'files': {'document_text': ('x.pdf', document.tobytes(), 'application/pdf')}}


def test_pdf_page_count_is_capped():
    '''
    An uploaded PDF with more pages than the `max_pdf_pages` server key is refused.
    '''
    assert_refused(post(READ_UPLOADED_PDF, server={names.MAX_PDF_PAGES: 2}, **pdf_upload(3)))


def test_a_pdf_over_the_page_cap_is_a_422_naming_the_limit():
    '''
    A PDF with more pages than `max_pdf_pages` is answered 422 with a problem response whose detail names the limit.
    '''
    response = post(READ_UPLOADED_PDF, server={names.MAX_PDF_PAGES: 2}, **pdf_upload(3))

    assert response.status_code == 422
    assert names.MAX_PDF_PAGES in response.json()['detail']


def test_pdf_page_count_is_capped_by_default():
    '''
    With no `server` key, a PDF of DEFAULT_PDF_PAGES_BELOW pages is refused.
    '''
    assert_refused(post(READ_UPLOADED_PDF, **pdf_upload(names.DEFAULT_PDF_PAGES_BELOW)))


def test_a_pdf_at_the_page_cap_is_read_control():
    '''
    Control: a PDF with exactly `max_pdf_pages` pages is read.
    '''
    assert post(READ_UPLOADED_PDF, server={names.MAX_PDF_PAGES: 2}, **pdf_upload(2)).status_code == 200


# --- time and concurrency --------------------------------------------------------------------------------------------

class SlowBackend(InMemoryBackend):
    '''Generation that blocks its worker thread, as real model work does, until released or `delay` passes'''

    def __init__(self, delay: float):
        '''
        Args:
            delay: longest time, in seconds, a generation blocks unless `release` is set.
        '''
        super().__init__(['ok'])
        self.delay, self.started, self.release = delay, threading.Event(), threading.Event()

    def generate(self, *args, **kwargs):
        '''
        Signal `started`, block until released or `delay` passes, then generate.

        Args:
            args, kwargs: the backend arguments, passed through.
        '''
        self.started.set()
        self.release.wait(self.delay)
        return super().generate(*args, **kwargs)


def test_slow_requests_time_out():
    '''
    With `request_timeout_seconds` set, a request whose generation is still blocked gets a 5xx shortly after the
    deadline.
    '''
    backend = SlowBackend(delay=2.0)
    app = make_app(QUIET_ECHO, backend, {names.REQUEST_TIMEOUT_SECONDS: 0.2})

    async def go():
        async with client_for(app) as client:
            start = time.monotonic()
            response = await client.post('/gen', **text_body('body'))
            return response, time.monotonic() - start

    response, elapsed = asyncio.run(go())
    backend.release.set()

    assert response.status_code >= 500
    assert elapsed < 1.5


def test_excess_concurrent_requests_get_503():
    '''
    With `max_concurrent_requests` of 1 and one request still generating, a second request gets 503 at once instead of
    waiting; the first completes normally.
    '''
    backend = SlowBackend(delay=3.0)
    app = make_app(QUIET_ECHO, backend, {names.MAX_CONCURRENT_REQUESTS: 1})

    async def go():
        async with client_for(app) as client:
            first = asyncio.create_task(client.post('/gen', **text_body('one')))
            assert await asyncio.to_thread(backend.started.wait, 2)
            try:
                second = await asyncio.wait_for(client.post('/gen', **text_body('two')), timeout=1)
            except TimeoutError:
                second = None  # it queued behind the first request
            finally:
                backend.release.set()
            return await first, second

    first, second = asyncio.run(go())

    assert first.status_code == 200
    assert second is not None, 'the second request waited instead of being refused'
    assert second.status_code == 503


def test_excess_concurrent_requests_are_refused_by_default():
    '''
    With no `server` key, of DEFAULT_CONCURRENT_BELOW simultaneous requests at least one is refused with 503 while
    generation is blocked.
    '''
    backend = SlowBackend(delay=3.0)
    app = make_app(QUIET_ECHO, backend)

    async def go():
        async with client_for(app) as client:
            tasks = [
                asyncio.create_task(client.post('/gen', **text_body('body')))
                for _ in range(names.DEFAULT_CONCURRENT_BELOW)
            ]
            done, _ = await asyncio.wait(tasks, timeout=1)  # only refused requests can finish while generation blocks
            refused = [task.result().status_code for task in done]
            backend.release.set()
            await asyncio.gather(*tasks)
            return refused

    assert 503 in asyncio.run(go())


class FailsOnceBackend(InMemoryBackend):
    '''
    A backend whose first generation raises and later ones succeed.
    '''
    def generate(self, *args, **kwargs):
        '''
        Raise on the first request (one model load so far), otherwise generate.

        Args:
            args, kwargs: the backend arguments, passed through.
        '''
        if not self.loads[1:]:
            raise RuntimeError('first request fails')
        return super().generate(*args, **kwargs)


@pytest.mark.parametrize('backend', [InMemoryBackend, FailsOnceBackend], ids=['after-success', 'after-failure'])
def test_a_finished_request_frees_its_concurrency_slot_control(backend):
    '''
    Control: with a limit of 1, a request that follows a finished one is served, whether the earlier one succeeded or
    failed.

    Args:
        backend: backend class: one that always succeeds, or one whose first generation fails.
    '''
    app = make_app(QUIET_ECHO, backend(), {names.MAX_CONCURRENT_REQUESTS: 1})
    responses = send(app, text_body('one'), text_body('two'))

    assert responses[-1].status_code == 200


def test_no_model_calls_start_after_the_deadline():
    '''
    Once a request has passed `request_timeout_seconds`, its program starts no further model calls: of eight slow calls
    in a loop, no more than three are made under a 0.2 second limit, even after waiting long enough for all of them.
    '''

    class CountingBackend(InMemoryBackend):
        def generate(self, *args, **kwargs):
            time.sleep(0.15)
            return super().generate(*args, **kwargs)

    backend = CountingBackend(['ok'])
    blocks = (
        '- text: go\n  contribute: [context]\n'
        '- repeat:\n    text:\n    - model: some/model\n      contribute: [context]\n  maxIterations: 8\n'
    )
    app = make_app(blocks, backend, {names.REQUEST_TIMEOUT_SECONDS: 0.2})

    async def go():
        async with client_for(app) as client:
            await client.post('/gen', **text_body('body'))
            await asyncio.sleep(1.5)  # long enough for all eight calls, if nothing stops them

    asyncio.run(go())

    assert len(backend.calls) <= 3
