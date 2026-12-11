'''
Resource limits for services: how much one request may consume (CWE-770, OWASP LLM10 "unbounded consumption").

A request must not be able to make a service read, loop, generate, render or wait without bound, so each of these has
a finite default that the operator may change in the PDL `server` section and a request cannot raise:

- `max_request_bytes`: largest request body, however it is sent (413)
- `max_repeat_iterations`: `repeat` iterations per request, shared by every loop in the program (422)
- `max_tokens`: ceiling on a model block's `max_tokens`; larger values are clamped to it
- `max_pdf_pages`: longest PDF a block will extract (422)
- `max_concurrent_requests`: requests in flight; more are refused at once (503) rather than queued
- `request_timeout_seconds`: the client gets a 504 after this, and the program starts no further model calls

Local runs (the CLI without a `server` section, the library) have no `Limits` and are bounded only by the fixed caps
on expression output (expressions.py) and WordLoom inclusions (prompts.py).  `RequestBudget` is the per-request state:
iterations used so far and the deadline.
'''

import time
from dataclasses import dataclass, fields


class LimitExceededError(ValueError):
    '''
    A request went over one of the service's resource limits; a service answers with an error, never a hang.  The
    message is fixed text naming the limit, never request data, because a service returns it as the problem's detail.
    '''


class DeadlineExceededError(LimitExceededError):
    '''A request ran past `request_timeout_seconds`, so the program stops before its next model call or iteration'''


@dataclass(frozen=True)
class Limits:
    '''The per-request limits of one service (defaults approved for 0.4.0; see the module docstring)'''

    max_request_bytes: int = 16 * 1024 * 1024
    max_repeat_iterations: int = 10_000
    max_tokens: int = 32_768
    max_pdf_pages: int = 1_000
    max_concurrent_requests: int = 8
    request_timeout_seconds: float = 600

    @classmethod
    def from_server(cls, server_config) -> 'Limits':
        '''
        The limits in a PDL `server` section, with defaults for keys it leaves out.

        Args:
            server_config: the `server` mapping

        Raises:
            ValueError: a limit is not a positive number (whole for everything but the timeout), so the service
                refuses to start rather than run unbounded
        '''
        values = {}
        for field in fields(cls):
            if field.name not in server_config:
                continue
            value = server_config[field.name]
            whole = field.type is int
            if isinstance(value, bool) or not isinstance(value, int if whole else int | float) or value <= 0:
                kind = 'a positive whole number' if whole else 'a positive number'
                raise ValueError(f'server {field.name} must be {kind}, got {value!r}')
            values[field.name] = value
        return cls(**values)


class RequestBudget:
    '''
    What one request has used of its limits: `repeat` iterations so far and the wall-clock deadline.

    Args:
        limits: the service's limits
    '''

    def __init__(self, limits: Limits):
        self.limits = limits
        self.iterations = 0
        self.deadline = time.monotonic() + limits.request_timeout_seconds

    def check_deadline(self) -> None:
        '''Raise DeadlineExceededError once the request's time is up'''
        if time.monotonic() > self.deadline:
            raise DeadlineExceededError('request_timeout_seconds passed; no further model calls are started')

    def count_iteration(self) -> None:
        '''Count one `repeat` iteration against the request's total, and check the deadline'''
        self.iterations += 1
        if self.iterations > self.limits.max_repeat_iterations:
            raise LimitExceededError('the request went over max_repeat_iterations')
        self.check_deadline()
