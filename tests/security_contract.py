'''
Names and bounds the security tests rely on for security options.

Most security tests assert only observable behaviour. An opt-out or a limit cannot be exercised without naming it,
though, so every such name lives in this one module. The `..._BELOW` values are not recommended defaults; they are the
loosest default each test accepts. See docs/security_hardening.md for the design.
'''

# Containment is on by default everywhere. These loosen it for a trusted, local run; a service refuses to start with it
CLI_ALLOW_ANY_PATH = '--allow-any-path'
LIBRARY_ALLOW_ANY_PATH = {'allow_any_path': True}  # keyword argument(s) of `make_program` and `run_pdl`

# Keys of the PDL file's `server` section (operator / author controlled, never settable by a request)
MAX_REQUEST_BYTES = 'max_request_bytes'  # larger bodies get 413
MAX_REPEAT_ITERATIONS = 'max_repeat_iterations'  # total per request, shared by all `repeat` blocks
MAX_TOKENS = 'max_tokens'  # ceiling on a model block's `max_tokens` (clamped, or the request fails)
MAX_CONCURRENT_REQUESTS = 'max_concurrent_requests'  # requests beyond this get 503 instead of queueing
REQUEST_TIMEOUT_SECONDS = 'request_timeout_seconds'  # the client gets an error once this has passed
MAX_PDF_PAGES = 'max_pdf_pages'  # longer PDFs fail the request

# Every cap must also have a finite default. The tests only require each default to be below these (generous) values
DEFAULT_REQUEST_BYTES_BELOW = 64 * 1024 * 1024
DEFAULT_REPEAT_ITERATIONS_BELOW = 200_000
DEFAULT_MAX_TOKENS_BELOW = 1_000_000
DEFAULT_CONCURRENT_BELOW = 100
DEFAULT_PDF_PAGES_BELOW = 5_000
DEFAULT_RENDERED_CHARS_BELOW = 50_000_000  # output of one `${ ... }` evaluation
DEFAULT_INCLUDED_BYTES_BELOW = 30 * 1024 * 1024  # total text one WordLoom load may include
