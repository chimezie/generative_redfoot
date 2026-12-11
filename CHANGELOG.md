# Changelog

## [Unreleased]

## [0.4.0] - 20261210

Security fixes for [issue 5](https://github.com/chimezie/generative_redfoot/issues/5) (file containment, no request
data in logs or errors, resource limits for services) and `redfoot-editor`, a block-based editor for PDL programs.
**Breaking changes** are marked; see README "Upgrading from 0.3".

### Added
- `redfoot-editor`: a local, block-based (Blockly 13.5.0, vendored) editor to view, create and change PDL programs in
  the browser, with a live YAML view and the interpreter's parse-time checks.  It runs no models.  YAML comments and
  quoting style are lost when a changed program is saved.  `parameters` and `for` are edited as name / value rows,
  empty optional fields are hidden until asked for, and blocks with problems show a warning
- `generative_redfoot.editor`: the framework-free core behind it (block definitions, YAML <-> workspace conversion,
  validation, contained file access), a FastAPI app (`editor.app.build_editor_app`), and an empty `[editor]` extra
- `scripts/vendor_blockly.sh` to upgrade the vendored Blockly build
- Extension block classes may declare how `redfoot-editor` draws them with a plain-data `EDITOR` attribute (title,
  colour, tooltip, and per key a kind, label, prominence, requirement and choices); without one, a block is derived
  from its nearest built-in ancestor and its declared keys.  A malformed `EDITOR` stops the editor at startup
- `--allow-any-path` (CLI) and `allow_any_path=True` (`make_program`): let a local run open files outside the PDL
  file's directory, with a warning for each; a program with a `server` section refuses the option
- `server` section limits, each with a default: `max_request_bytes` (16 MiB), `max_repeat_iterations` (10,000 per
  request), `max_tokens` (32,768), `max_pdf_pages` (1,000), `max_concurrent_requests` (8) and
  `request_timeout_seconds` (600).  A limit that is not a positive number stops the service from starting
- `extension_api.contained_path` (`generative_redfoot.paths`): the containment check, for extension blocks that open
  files (`self._open_path(path, what)` on a block)
- `generative_redfoot.limits`: `Limits`, `RequestBudget`, `LimitExceededError`, `DeadlineExceededError`
- `run_pdl(..., allow_any_path=True)`, and `paths.OutsideRootsError` (a `ValueError`) for a path outside every allowed
  directory
- `redfoot-editor`: the `server` block has fields for the six limit keys and reports a limit that is not a positive
  number; editor errors use the standard status titles, and an unexpected failure gives only an incident id

### Changed
- `cli.check_cache_shape`: the `cache` section's layout check, split out of `prepare_caches` so it can be used without
  building a cache
- **Breaking:** every file a program opens (`read`, `PDF_filename_*`, `read_from_wordloom`, `cot_prefix`) must be
  inside the program's directory (the PDL file's directory for the CLI); a loom may also be in the prompts directory.
  An outside path is refused without being named
- **Breaking:** relative `PDF_filename_*` paths and looms named with a directory part (`./name.toml`) resolve from the
  program's directory instead of the current directory
- **Breaking:** service errors are RFC 9457 `application/problem+json` responses with an incident id and no error
  message (415, 404 and 405 included); the log has the same id with the exception type and stack frames
- **Breaking:** a service request prints nothing and never runs verbose, whatever `--verbose` says; the service log has
  no request values (see Security)
- **Breaking:** more than `max_concurrent_requests` requests in flight get 503 instead of waiting; generation still runs
  one request at a time
- A request over `max_repeat_iterations` or `max_pdf_pages` gets 422 with a `detail` naming the limit, logged as a
  warning without stack frames
- **Breaking:** file inclusion in a bare-filename loom is relative to, and confined to, the prompts directory instead
  of the project root (`file:schema.json`, not `file:prompts/schema.json`)
- The service runs uvicorn without an access log, which would record request query strings
- `${ ... }` expressions can no longer change context lists or dicts in place (`append`, `update`, ...)
- All logging goes through named loggers with lazy `%` arguments; ruff's `G` rules are on

### Fixed
- `redfoot-editor` with `GENERATIVE_REDFOOT_ROOT` set to something that is not a directory exits with a message
  instead of a traceback
- A `PDF_*` block without PyMuPDF installed makes the CLI exit with `<pdl file>: PDF reading requires the pymupdf
  package; install it with: pip install 'generative_redfoot[pdf]'` instead of an `ImportError` traceback
  (`MissingDependencyError`, an `ImportError` subclass; `--verbose` still shows the traceback)

### Security
Fixes for [issue 5](https://github.com/chimezie/generative_redfoot/issues/5); a request value or model output may no
longer use the program's authority:
- File containment (CWE-22, CWE-73): paths from requests, model output or the PDL file are resolved and must stay
  inside the allowed directories; file descriptors, byte paths and NUL bytes are refused (NUL as a 400)
- No request values in logs or output (CWE-532): not prompts, completions, form values or field names, uploads, header
  values, `def` values or rejected paths
- No internals in error responses (CWE-209): problem+json with an incident id only
- Resource limits (CWE-770): the `server` limits above, plus at most 32 million characters from one `${ ... }`
  evaluation and 16 MiB of included files per WordLoom load, everywhere
- Expressions run in Jinja's `ImmutableSandboxedEnvironment`.  Format widths and precisions past the output cap
  (`str.format`, `str.format_map`, the `%` operator and the `format` filter, including `{0:>N}` and `%(name)Nd`) are
  refused before the string is built
- Dependency minimums: `jinja2>=3.1.6` (CVE-2025-27516), `starlette>=1.3.1` (CVE-2026-54283)

## [0.3.0] - 20261130

Brings the project current with mlx-lm and WordLoom after a year, makes it testable off Apple hardware, and aligns
its core blocks with PDL (`${ ... }` expressions, `defs`, `read`, `repeat`, roles, key validation). 
Adds an extension API for new block types

Verified
on Apple Silicon (unit, integration, OCR, CLI and service runs). **Breaking changes** are marked; see README
"Upgrading from 0.2".

### Added
- `generation.py`: `MLXBackend` (the only module that touches mlx / mlx-lm) and an `InMemoryBackend` test double
- `prompts.py`: shared WordLoom loader (lexical path resolution, file-inclusion enabled, cached by the mtimes of the
  loom file and the files beside / below it)
- `pdf_text.py`: one bytes-based PDF extraction function shared by all `PDF_*` blocks, with a timing log,
  whitespace-normalized OCR, and a SHA-256-keyed in-memory result cache
- `--trust-remote-code` option (default off), passed through to mlx-lm
- `enable_thinking` model parameter, passed to the chat template
- Unit tests (loader, loom block, caching / generation logic, PDF extraction, service) and integration tests (mlx, OCR)
- `AGENTS.md`: the one tracked instruction file for coding agents (layout, conventions, testing and prompt rules);
  skills and per-tool files such as `CLAUDE.md` are added locally with `oori-seed-repo` and are git-ignored
- `.gitignore`; README sections for installation, sampling parameters, block reference, PDL
  compatibility, cache modes, request handling, Tesseract setup, environment variables, development, upgrading and
  roadmap; `design_patterns.md` section on owned boundaries / testability
- PDL `${ ... }` expressions (`expressions.py`): a string that is exactly one expression returns its typed value,
  mixed strings render to text, lists and dicts are evaluated recursively, `pdl_context` exposes the message list, and
  bad expressions raise `ValueError`s naming them.  Applied to values written in the PDL file (`text`, `read`,
  `message`, model `parameters` and string `input`, `PDF_*`); the legacy `{ $name }` reference still resolves context
  values
- `defs` is evaluated at the start of the block that declares it (later entries can use earlier ones; a block's result,
  a legacy `{ $name }` value or an expression can be bound), and `def` binds the result of any block.  Every block
  returns its result.  A text item or string `input` that is exactly one `${ ... }` is contributed as text.  A `defs` entry overwrites a variable of the same name
  (including `-v` and request variables), as in PDL
- `repeat` accepts `while`, `for` (one iteration per position, binding each name), `maxIterations` and `index`;
  `until` is now a full expression
- `read` of a filename, a default standard-input prompt, and `multiline` (read to end of file); relative file paths
  resolve from the PDL file's directory
- Role inheritance: nested blocks take their container's role unless they set one; model blocks stay `assistant`, and
  a model's `input` starts from `user`
- Unknown block keys are rejected before the block is built, suggesting the closest valid spelling; a subclass of a
  checked block is checked against its inherited keys, and only classes declaring neither `KEYS` nor `TRIGGER_KEYS`
  are unchecked
- `PDLBlock`: a base class for new blocks that handles block-level `defs`, contribution and role propagation, so a
  simple block only implements `run` (and `children` when it has nested blocks)
- `TRIGGER_KEYS` and a default `dispatch_check`: a block class claims mappings by key, and the default validates keys
  before construction, including keys inherited from base classes
- `ParseDispatcher.register`: register extension classes with conflict detection on `TRIGGER_KEYS`, optionally
  inserting `before` another class or using `override=True`
- `--extension` option: load block classes from an importable Python module or a `.py` file through a
  `register(dispatcher)` hook or a `BLOCKS` iterable (repeatable, applied in order before the program is built); a `.py`
  plugin can import modules beside it
- `extension_api.py`: the supported extension-author surface (`PDLBlock`, `ParseDispatcher`, `run_pdl`, `PDLRun`,
  `InMemoryBackend` and the built-in block bases) that does not import mlx
- `examples/pdf_service/`: a public PDF briefing service exercising the server, WordLoom prompts with file
  inclusion, a quantized prefix cache, and OCR
- `examples/custom_block/`: adds a `critique_model` block as an `--extension` plugin, with no driver script
- README: the annotated chained-calls image now has a text version in current syntax (`${ context_file }`,
  `prompts/` loom lookup), run by the test suite
- README diagrams under `docs/`, drawn with open-diagram from JSON sources: a systems map (Object Model) and, under
  "How an extension runs", how the `examples/custom_block/` plugin is registered, parsed and executed

### Changed
- **Breaking:** requires Python 3.12+, mlx-lm >= 0.32, WordLoom >= 0.10.1; build backend is hatchling
- Releases are published by a separate `publish.yml` workflow on `v*` tags, with PyPI trusted publishing instead of
  an API token; it runs the lint and unit tests and checks that the tag matches the package version first.  The
  source distribution is limited to `src/`, `tests/`, `examples/` and the top-level docs
- **Breaking:** prefix caching follows the mlx-lm convention (`continue_final_message`; only the suffix after the
  cached prefix is sent). Prefix cache files from earlier versions must be regenerated
- **Breaking:** `read_from_wordloom` bare filenames resolve under `prompts/` (use `./name.toml` for the old
  behavior); items with markers are rendered through WordLoom
- **Breaking:** `kv_bits` defaults to no quantization, as documented (was 4); `kv-bits` is accepted with a warning
- Internal cache (`cache: '*'`) tracks the tokens it holds and sends only new ones, trimming or rebuilding as needed
- MLX blocks moved out of the CLI closure into `extensions/mlx.py`; the CLI is thin and `build_app` is testable
- Models are loaded once per process instead of for every block / request
- The service runs requests one at a time on one dedicated worker thread (MLX streams are thread-local)
- Clear error when Tesseract (needed by the `*_ocr` modes) is missing
- `--top-k` default is 0 (disabled); the version is defined once, in `generative_redfoot/__init__.py`
- **Breaking:** a literal `${` in a PDL string is now an expression
- **Breaking:** `read: <string>` now reads that file (it used to fall through to standard input); `read:` without a
  `message` uses a default prompt instead of failing; relative `read` paths resolve from the PDL file's directory
- **Breaking:** `repeat`'s `until` must evaluate to a boolean, and a `repeat` with none of `until`, `while`, `for`,
  `maxIterations` is an error.  The usual `until: "${ question == 'quit' }"` form is unchanged
- **Breaking:** nested blocks inherit their container's `role`, and a text item joins the previous message only when
  the role matches.  Each block's contribution still reaches a later model as its own message, and a finished
  list-form `text` still merges neighbouring same-role text messages.  String items in a `text` block honour its
  `contribute`
- **Breaking:** stray block keys now fail when the program is built instead of being ignored
- `def` now binds `text` and `repeat` results too; `defs` is no longer ignored, and `PDLProgram.execute` returns its
  text's result
- `jinja2` is a dependency
- **Breaking:** `content_model`'s `max_kv_size` defaults to none (the cache is not capped; it was 10000), and
  combining it with `kv_bits` is an error, because mlx-lm cannot quantize a size-capped cache
- **Breaking:** form fields never override operator `-v` variables, and a form field named `_` is ignored; the
  ignored field names are logged at WARNING (never their values)
- **Breaking:** `PDF_raw_read_*` accept an upload, `bytes` or `bytearray` as PDF content and never open a path; a
  `str` is UTF-8 PDF content.  `PDF_filename_*` remains the way to read a file
- **Breaking:** `read` with a written `${ ... }` value must evaluate to a non-empty path (an empty or non-path value
  raises a `ValueError` naming the expression); `read:` with no value is the only standard-input form, and it is
  unavailable in a service
- **Breaking:** an unrecognised block raises `ValueError` (was `RuntimeError`)
- `until`, `while` and `maxIterations` ignore surrounding whitespace, so YAML block scalars (`>` / `|`) work; a
  `repeat` body may be a string or list, treated as a `text` block
- The CLI reports run-phase author mistakes (`ValueError`, `KeyError`, `FileNotFoundError`) as
  `<pdl file>: <message>` without a traceback, no longer treats `RuntimeError` as an author mistake, and re-raises
  the original exception with `--verbose`

### Removed
- **Breaking:** Toolio integration (`structured_output` blocks)
- Dependencies on `ogbujipt`, `transformers` (transitive via mlx-lm), `pytest`, `tqdm`
- Temp-file fallback for opening PDFs (the byte stream is opened with an explicit filetype)
- The `alpha_one` extra: alpha-one-mlx is not on PyPI, so the extra made the project unresolvable for `uv run` /
  `uv sync`; install alpha-one-mlx separately to use `alpha_one` blocks

### Fixed
- `top_p` was ignored outside Alpha-One generation
- A plain-string `input:` on a model block raised an error; it is now a user message
- Internal cache state is discarded when a generation fails, instead of being trusted on the next call
- PDF pages are no longer glued together (`patient` + `was` -> `patientwas`)
- `items:` tolerates repeated or trailing whitespace; the APS block fetches nltk data once per process
- `draft_model` on a `content_model` block is ignored with a warning; the draft-cache error explains the alternative
- Service: crash on a default `log_level`; final-message `assert` replaced by a 500 response; elapsed time logged in
  seconds; debug prints removed
- Undeclared dependencies on `fastapi`, `uvicorn`, `python-multipart`; wrong `pyaml` package name
- A user turn after an assistant reply is no longer appended to that reply
- A list-form `text` prints its strings as plain text instead of pretty-printing an empty string
- Every failure while evaluating a `${ ... }` expression is a `ValueError` containing the expression, the original
  exception type and its message
- A malformed `cache` section, a missing `content_model` `name` / `file`, or a misspelled cache key (e.g. `nmae:`)
  raises a clear `ValueError` instead of a bare `KeyError`
- The WordLoom cache signature prunes hidden directories, `__pycache__` and `node_modules`, stops after 500 files
  with one process-wide warning, and skips files that vanish mid-walk
- A WordLoom marker that is also a `file:` inclusion is filled from the file instead of raising a missing-variable
  error; a context variable of the same name still overrides it
- Prefix caches store the render date as `date_string` in their metadata, so a cache built before midnight still
  matches a Llama 3.x-style template that embeds today's date

### Known limitations
- Alpha One reasoning is carried over unchanged and unverified against current alpha-one-mlx / mlx-lm
- PDL coverage is a subset (README "PDL compatibility"): no `parser`, `if`, `include`, code blocks or remote models
- A stuck request blocks the one-at-a-time service; there is no per-request timeout
- There is no limit on request size or prompt length (the default `content_model` cache is uncapped)
- Loaded models stay in memory for the life of the process
- The `eos_token` model parameter is ignored when a model block uses a named prefix cache
- A model block whose `contribute` omits `context` clears the whole message list (inherited from earlier versions)
- `PDF_filename_*` relative paths resolve from the current directory, while `read` paths resolve from the PDL
  file's directory
- Named prefix caches are re-read from disk on every request
- Caching applies only to the built-in MLX model blocks; custom blocks get none

## [0.2] - 20251119

### Added
- Detailed documentation on Generative Redfoot's design patterns and architecture
- Prompt caching capabilities with mlx-lm support for efficient inference
- FastAPI service deployment for PDL programs with RESTful API endpoints
- Four new PDF reading modes: PDF_raw_read_ocr, PDF_raw_read_txt, PDF_filename_ocr, and PDF_filename_txt
- Support for draft models with speculative decoding for faster inference
- Advanced cache preparation using content_model directive with quantization parameters
- Form data processing support in web service endpoints
- Loom markers display in verbose info output
- Multi-modal input processing capabilities
- Service orchestration with request body marker binding and content type handling

### Changed
- Enhanced PDL model with contextual state management and multi-modal input support
- Refactored CLI with improved context management and caching mechanisms
- Migrated wordloom extension to separate loom package to avoid import conflicts
- Replaced PyPDF2 with PyMuPDF for more robust PDF processing with OCR support
- Enhanced PDFRead class with file path validation and UploadFile integration
- Improved CLI documentation with caching and service deployment details
- Added type conversion for sampling parameters (temperature, min_p, top_k) to ensure proper data types
- Enhanced form data processing to handle UploadFile objects properly
- Improved error handling for PDF content processing with temporary file fallback

### Fixed
- Fixed PDF text extraction logic and removed unused dispatch_check abstract method
- Fixed content type validation in FastAPI service endpoints to make it optional
- Fixed cache loading to extract messages from cache metadata when loading from cache
- Fixed context initialization in CLI when no variables are provided
- Fixed time logging in service requests to show minutes properly

