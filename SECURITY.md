# Security policy

## Supported versions

Security fixes go into the latest release.

| Version | Supported |
|---|---|
| 0.4.x | yes |
| 0.3.x and earlier | no; upgrade (see [Upgrading from 0.3](README.md#upgrading-from-03)) |

## Reporting a vulnerability

Please report privately, not in a public issue or pull request: use
[Report a vulnerability](https://github.com/chimezie/generative_redfoot/security/advisories/new) on this repository's
Security tab.  Say which version you ran, what you did, what happened and what you expected, with a small PDL program
or request that shows it if you can.  Never include real patient data or other personal information; use made-up
values.

## What the project protects against

A PDL program runs with the authority of whoever wrote and started it.  Request data and model output have none, and
the interpreter is meant to keep them from borrowing it:

- a program opens only files inside its own directory (and, for WordLoom files, the prompts directory);
- a service keeps request values out of its log, output and error responses;
- a service limits what one request can consume.

Reports of any of these failing are in scope.  See [Service Deployment](README.md#service-deployment) for the details.

## What it does not protect against

- **A malicious PDL file or extension.**  Both are trusted code: `--extension` runs Python, and a program chooses its
  models and prompts.  Run only programs and extensions you trust.
- **Untrusted models.**  `--trust-remote-code` runs code from a model repository; leave it off unless you trust it.
- **Exposure to a network you do not control.**  Neither the service nor `redfoot-editor` has authentication or TLS.
  Put a service behind a proxy that provides them, and keep the editor on the local machine.
- **Prompt injection.**  Text in a document or request can steer what a model says.  Treat model output as untrusted.
