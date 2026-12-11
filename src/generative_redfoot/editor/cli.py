'''
The `redfoot-editor` command: serve the block-based PDL editor for the files under one directory.

Extensions are chosen here, by whoever starts the server, and never by the browser, because loading one runs its code.
'''

import os
from pathlib import Path

import click
import uvicorn

from generative_redfoot.cli import load_extensions, make_dispatcher
from generative_redfoot.editor.app import LOCAL_HOSTS, build_editor_app
from generative_redfoot.editor.specs import EditorDeclarationError
from generative_redfoot.prompts import ROOT_ENV


@click.command()
@click.option(
    '--root',
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help=f'Directory whose PDL files can be edited [default: ${ROOT_ENV}, else the current directory]',
)
@click.option('--host', default='127.0.0.1', show_default=True, help='Address to listen on (there is no login)')
@click.option('--port', default=8710, show_default=True, type=click.IntRange(0, 65535))
@click.option(
    '--extension',
    'extensions',
    multiple=True,
    metavar='MODULE',
    help='Load block classes from a Python module or .py file (repeatable)',
)
def main(root, host, port, extensions):
    '''Edit PDL (Prompt Declaration Language) programs as blocks in a web browser.'''
    root = (root or Path(os.environ.get(ROOT_ENV) or Path.cwd())).resolve()
    if not root.is_dir():  # --root is checked by click; the environment variable is not
        raise click.ClickException(f'{ROOT_ENV} is not a directory: {root}')
    dispatcher = make_dispatcher()
    load_extensions(extensions, dispatcher)
    allowed_hosts = LOCAL_HOSTS
    if host not in LOCAL_HOSTS:
        click.echo(
            f'WARNING: listening on {host}. The editor has no login: anyone who can reach it can read and overwrite '
            f'the PDL and YAML files under {root}.',
            err=True,
        )
        allowed_hosts = None  # the names clients will use for an exposed server cannot be known here
    try:
        app = build_editor_app(root, dispatcher, allowed_hosts)
    except EditorDeclarationError as exc:
        raise click.ClickException(str(exc)) from None
    address = f'[{host}]' if ':' in host else host
    click.echo(f'Editing {root} at http://{address}:{port}/')
    uvicorn.run(app, host=host, port=port, log_level='warning')


if __name__ == '__main__':
    main()
