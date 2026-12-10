'''
Object PDL Model

Generative Redfoot: A generative, conversational workflow and multi-agent system using PDL and MLX.
This module implements the core object model for the PDL (Prompt Declaration Language) system that
enables declarative, composable AI workflows following the design patterns documented in the project.

The system takes a Prompt Declaration Language (PDL) file and generates a finite state generative machine
as Python objects for a subset of the PDL language. These objects (the "programs" in particular) can
be executed as web services or locally, implementing the core concepts of contextual state management,
declarative composition, and extension-based architecture. The objects maintain conversational context
through an accumulated context that can be updated and shared across PDL blocks, enabling complex
multi-step workflows where each step builds on previous results.

The model evaluation is implemented using mlx for efficient inference, supporting the Advanced Caching
and Optimization design pattern with both internal and external caching mechanisms.

This system recasts the original Redfoot concept with firm roots in declarative and RESTful principles
in how generative AI actions and capabilities can be composed and orchestrated.

[1] https://jtauber.com/redfoot/
[2] https://github.com/IBM/prompt-declaration-language
[3] https://arxiv.org/pdf/2410.19135

'''

import difflib
import logging
import sys
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4
from typing import Any

from fastapi import UploadFile

from generative_redfoot.expressions import evaluate, resolve_variable_reference, stringify
from generative_redfoot.pdf_text import extract_pdf_text
from generative_redfoot.service_utils import ClientInputError


def pretty_print_list(my_list, sep=', ', and_char=', & '):
    return (
        and_char.join([sep.join(my_list[:-1]), my_list[-1]])
        if len(my_list) > 2
        else f'{my_list[0]} and {my_list[1]}'
        if len(my_list) == 2
        else my_list[0]
    )


DEFAULT_READ_MESSAGE = 'How can I help you?: '

# Keys every block may carry, in addition to the ones its own class declares in KEYS
COMMON_KEYS = frozenset({'description', 'def', 'defs', 'role', 'contribute'})


def merge_adjacent_messages(context: dict):
    '''Merge neighbouring messages that share a role when both contents are strings (other contents stay apart)'''
    merged = []
    for message in context.get('_', []):
        last = merged[-1] if merged else None
        if last and last['role'] == message['role'] and isinstance(last['content'], str) \
                and isinstance(message['content'], str):
            last['content'] += message['content']
        else:
            merged.append(message)
    if '_' in context:
        context['_'] = merged


def validate_block_keys(item: Mapping, klass, extra_keys=()):
    '''
    Reject keys a block class does not declare. A class is checked when any class in its MRO declares KEYS or
    TRIGGER_KEYS; classes that declare neither (extensions written outside this repository) are left unchecked, so
    adding a block should not silently break existing programs.
    '''
    declared = [
        base.__dict__[name]
        for base in klass.__mro__
        for name in ('KEYS', 'TRIGGER_KEYS')
        if name in base.__dict__
    ]
    if not declared:
        return
    allowed = COMMON_KEYS | set(extra_keys)
    for keys in declared:
        allowed |= set(keys)
    unknown = [key for key in item if key not in allowed]
    if not unknown:
        return
    key = unknown[0]
    close = difflib.get_close_matches(str(key), sorted(allowed), n=1)
    hint = f'did you mean {close[0]!r}?' if close else f'valid keys: {", ".join(sorted(allowed))}'
    raise ValueError(f'Unknown key {key!r} for block type {klass.__name__}; {hint}')

PDL = '''
description: chatbot
text:
- read:
  message: "What is your query?\n"
  contribute: [context]
- repeat:
    text:
    - model: google/gemma-2-9b-it
    - def: question
      read:
      contribute: [context]
      message: "Enter a query or say 'quit' to exit"
  until: "${ question == 'quit' }"
'''

PDL2 = '''
description: program
text:
- model: google/gemma-2-9b-it
  parameters:
    temperature: 0.6
    min_p: .03
    max_tokens: 600
  input:
    contribute: [context]
    text:
    - read: some_file.txt
      contribute: [context]
    - read: other_file.txt
      contribute: [context]
    - |

      Long text.'''


PDL3 = '''
description: program
cache: prompt_cache.safetensors
text:
- read_from_wordloom: file.loom
  items: "question answer"
  contribute: [context]
'''

PDL4 = '''
description: program
text:
- role: "system"
  text: "Do stuff well"
'''

PDL5 = '''
description: program
defs:
  file: /tmp/file.txt
text:
  - role: system
    text: foo
    contribute: [context]
  - text: bar
'''

class PDLSecurePathResolver(ABC):
    def _validate_and_resolve(self, path) -> Path:
        '''Return a resolved path inside the program's base_dir, or raise without echoing paths.'''
        if not isinstance(path, str | os.PathLike) or not path:
            raise ValueError('read got an empty/invalid path')
        if '\x00' in os.fspath(path):
            raise ClientInputError('read got an empty/invalid path')

        root = self.program.base_dir.resolve()  # resolve the root too, so a symlinked base still matches
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = root / candidate

        try:
            resolved = candidate.resolve(strict=True)  # follows links; fails closed on dangling/loop
        except (OSError, RuntimeError):
            # Distinguish "outside" (path-free) from "missing inside" (CLI still names the file)
            fallback = candidate.resolve(strict=False)
            if not fallback.is_relative_to(root):
                raise ValueError('read path is outside the program directory') from None
            raise FileNotFoundError(f'File not found: {fallback}') from None

        if not resolved.is_relative_to(root):
            if self.program.allow_any_path:
                logging.warning('Allowing path outide of base as specified')
            else:
                raise ValueError('read path is outside the program directory')

        return resolved

class PDLObject(PDLSecurePathResolver):
    '''
    Abstract base class that implements the foundation for the Contextual State Management design pattern.
    All PDL objects inherit from this class and participate in maintaining and updating the conversational
    context that enables complex multi-step workflows where each step builds on previous results.

    The context is accumulated and shared across PDL blocks, supporting the core concept of generative AI
    workflows as described in the project documentation.
    '''

    @abstractmethod
    def execute(self, context: dict, verbose: bool = False) -> Any:
        '''Execute the PDL block as part of the declarative composition pattern.

        Args:
            context: The execution context dictionary that maintains conversational state
                     across PDL blocks, implementing the Contextual State Management pattern
            verbose: Whether to print verbose execution information

        Returns:
            Any: The result of executing this PDL block
        '''
        pass


class TextCollator(PDLObject):
    def __init__(self, content: Any, program):
        self.program = program
        self.content = (
            content
            if isinstance(content, str)
            else list(map(lambda i: self.program.dispatcher.handle(i, self.program), content))
        )


class PDLStructuredBlock:
    '''
    Implements the structured block pattern that supports the declarative composition design pattern.
    These blocks enable flexible, composable AI workflows by allowing different types of content and
    behavior to be specified declaratively in PDL files.

    Optional keywords for block: "description", "def", "role", and "contribute" currently

    - description: is a special comment for documentation
    - def: assigns the result of the block to a variable, supporting variable references and protocol binding
    - defs: creates multiple variable definitions, each with its own name 𝑥 and a value given
      by a nested PDL program, supporting the Contextual State Management design pattern:
    - role: causes the data resulting from a block to be decorated with a role, such as ‘user’,
      ‘assistant’, or ‘system’. If a block does not have an explicit role: , it defaults to
      ‘assistant’ for model blocks and to ‘user’ for all other blocks. Inner nested blocks have
      the same role as their outer enclosing block, maintaining conversational context.
    - contribute: [specifies] a (possibly empty) subset of the two destinations ‘result’ or
      ‘context’. By default, every block contributes to both its own result and the background
      context for later LLM calls. [..] [can limit] the contribution of a block to just the
      context to declutter the output, supporting the Contextual State Management design pattern.

    This structure enables the core concept of maintaining conversational context through accumulated
    context that can be updated and shared across PDL blocks, as described in the project documentation.
    '''

    default_contribution = ['context', 'result']
    default_role = 'user'
    inherits_role = True  # a model block keeps its own default role instead of inheriting its container's

    @classmethod
    def dispatch_check(cls, item: Mapping, program: PDLObject):
        '''Claim a mapping when one of this class's TRIGGER_KEYS is present, after checking its keys first'''
        trigger_keys = getattr(cls, 'TRIGGER_KEYS', None)
        if not trigger_keys or not any(key in item for key in trigger_keys):
            return None
        validate_block_keys(item, cls)
        return cls(item, program)

    def _get_common_attributes(self, item: Mapping):
        self.contribute = item.get('contribute', self.default_contribution)
        self.explicit_role = 'role' in item  # an inherited role must not override an explicit one
        self.role = item.get('role', self.default_role)
        self.var_def = item.get('def')
        self.description = item.get('description')
        self.defs = {k: v for k, v in item.get('defs', {}).items()}

    def resolve_roles(self, inherited_role: str = 'user'):
        '''Resolve this block's role once, after the tree is built (containers recurse into their children)'''
        if not self.explicit_role and self.inherits_role:
            self.role = inherited_role

    def add_message(self, context: dict, content, role: str | None = None, merge: bool = False):
        '''
        Add a contribution to the message list as a new message. With `merge` (string items of a `text` block), it
        is appended to the last message instead when that message has the same role and both contents are strings.
        '''
        role = self.role if role is None else role
        messages = context.setdefault('_', [])
        if merge and messages and messages[-1]['role'] == role:
            last = messages[-1]
            if isinstance(last.get('content'), str) and isinstance(content, str):
                last['content'] += content
                return
        messages.append({'role': role, 'content': content})

    def _handle_execution_contribution(self, content: list | str, context: dict):
        if content:
            if 'result' in self.contribute:
                print(content)
            if 'context' in self.contribute:
                self.add_message(context, content)  # its own message; a list-form text merges neighbours when done
        if self.var_def:  # `def` binds the result even when it is empty
            logging.debug(f'Defining variable {self.var_def} with value {content}')
            context[self.var_def] = content

    def _execute_defs(self, context: dict, verbose: bool = False):
        '''
        Evaluate this block's `defs` (in order) before its own content runs. A legacy `{ $name }` reference binds that
        variable's value; a value that is a block is executed with `contribute: []` against a copy of the context, so
        only its result is bound here; anything else is evaluated as an expression. Like PDL, `defs` overwrites
        variables of the same name (including ones passed in with `-v` or bound from a request).
        '''
        for name, value in self.defs.items():
            resolved = resolve_variable_reference(value, context)
            if resolved is not value:
                context[name] = resolved
                continue
            block = None
            if isinstance(value, Mapping):
                # None means "not a block"; errors from building a block (e.g. a nested typo) propagate
                block = self.program.dispatcher.build({**value, 'contribute': []}, self.program)
            if block is None:
                context[name] = evaluate(value, context)
                continue
            sandbox = dict(context)
            if '_' in context:
                sandbox['_'] = [dict(message) for message in context['_']]  # no message leaks back out
            context[name] = block.execute(sandbox, verbose=verbose)

    def descriptive_text(self):
        var_suffix = f' -> ${self.var_def}' if self.var_def else ''
        if self.defs:
            var_suffix = var_suffix + f' (defining: {self.defs})'
        output_destination = ', '.join(self.contribute) if self.contribute else 'N/A'
        return f'outputs to {output_destination} as {self.role}{var_suffix}'


class PDLBlock(PDLObject, PDLStructuredBlock):
    '''
    Base class for new blocks: implement `run` for the block's work and `children` for nested blocks.

    `execute` runs the block-level `defs` first, then `run`, then contributes the result. A subclass that needs
    different execution can still override `execute` entirely.
    '''

    def __init__(self, item: Mapping, program):
        self.program = program
        self._get_common_attributes(item)

    def run(self, context: dict, verbose: bool = False):
        '''Do the block's work and return its result; subclasses must implement this or override execute'''
        raise NotImplementedError(f'{type(self).__name__} must implement run() or execute()')

    def execute(self, context: dict, verbose: bool = False):
        self._execute_defs(context, verbose)
        result = self.run(context, verbose)
        self._handle_execution_contribution(result, context)
        return result

    def children(self):
        '''Nested blocks whose roles should follow this block's role; subclasses may return their children'''
        return []

    def resolve_roles(self, inherited_role: str = 'user'):
        super().resolve_roles(inherited_role)
        for child in self.children():
            if isinstance(child, PDLStructuredBlock):
                child.resolve_roles(self.role)


class PDLText(TextCollator, PDLStructuredBlock):
    '''
    PDL blcck for creating data

    Example:
        >>> import yaml
        >>> program = PDLProgram(yaml.safe_load(PDL))
        >>> program.text.role
        'user'

        >>> p = PDLProgram(yaml.safe_load(PDL4))
        >>> p.text.role
        'user'
        >>> p.text[0].role
        'system'


        >>> p = PDLProgram(yaml.safe_load(PDL5))
        >>> p.descriptive_text()
        "outputs to context, result as user (defining: {'file': '/tmp/file.txt'})"
        >>> len(p.text)
        2

        >>> p.text[0]
        PDLText('foo' [outputs to context as system])

        >>> p.text[1]
        PDLText('bar' [outputs to context, result as user])

        >>> p.text[0].role
        'system'

        >>> p.text[0].contribute
        ['context']

        >>> p.text[1].contribute
        ['context', 'result']

        >>> p.execute(verbose=True)
        Executing: program
        bar
        'bar'
        >>> p.evaluation_environment
        {'_': [{'role': 'system', 'content': 'foo'}, {'role': 'user', 'content': 'bar'}]}

    '''

    KEYS = frozenset({'text'})
    TRIGGER_KEYS = frozenset({'text'})

    def __init__(self, content: Any, program: PDLObject):
        super().__init__(content['text'], program)
        self._get_common_attributes(content)
        self.program = program

    def __repr__(self):
        content_str = f"'{self.content}'" if isinstance(self.content, str) else f'{self.content}'
        return f'PDLText({content_str} [{self.descriptive_text()}])'

    def __iter__(self):
        return iter(self.content)

    def __getitem__(self, index: int):
        return self.content[index]

    def __len__(self):
        return len(self.content)

    def resolve_roles(self, inherited_role: str = 'user'):
        super().resolve_roles(inherited_role)
        if isinstance(self.content, list):
            for item in self.content:
                if isinstance(item, PDLStructuredBlock):
                    item.resolve_roles(self.role)

    def execute(self, context: dict, verbose: bool = False):
        '''Execute the text block and return the joined result of its items'''
        self._execute_defs(context, verbose)
        parts = []
        if isinstance(self.content, str):
            text = stringify(evaluate(self.content, context))  # `${ n }` alone is typed; a text item is text
            self._contribute_string(text, context)
            parts.append(text)
        else:
            for item in self.content:
                if isinstance(item, str):
                    text = stringify(evaluate(item, context))
                    self._contribute_string(text, context)
                    parts.append(text)
                else:
                    result = item.execute(context, verbose=verbose)  # the child contributes itself to the context
                    if 'result' in getattr(item, 'contribute', []) and result is not None:
                        parts.append(result)  # the return value is only for this block's result
            # Each child added its own message, so a model inside this list saw them separately; now that the list
            # is done, merge neighbouring same-role text messages (the prefix-cache flow relies on this shape)
            merge_adjacent_messages(context)
        result = ''.join(map(stringify, parts))
        if self.var_def:
            context[self.var_def] = result
        return result

    def _contribute_string(self, text: str, context: dict):
        '''A string item prints / joins the context according to the `contribute` of its containing text block'''
        if 'result' in self.contribute:
            print(text)
        if 'context' in self.contribute:
            self.add_message(context, text, merge=True)


class PDLRead(PDLObject, PDLStructuredBlock):
    KEYS = frozenset({'read', 'message', 'multiline'})
    TRIGGER_KEYS = frozenset({'read'})

    def __init__(self, pdl_block: Mapping, program: PDLObject):
        self.program = program
        self.read_from = pdl_block.get('read')
        self.message = pdl_block.get('message')
        self.multiline = pdl_block.get('multiline', False)
        self._get_common_attributes(pdl_block)

    def __repr__(self):
        if self.message:
            return f"PDLRead('{self.message}' [{self.descriptive_text()}])"
        else:
            return f"PDLRead( from '{self.read_from}' [{self.descriptive_text()}])"

    def execute(self, context: dict, verbose: bool = False):
        self._execute_defs(context, verbose)
        resolved = resolve_variable_reference(self.read_from, context)
        if resolved is not self.read_from:  # legacy `{ $name }`: the path is used exactly as it is given
            file_name = resolved
            if verbose:
                logging.debug(f'Reading {file_name} from context')
            content = self._read_file(resolved)
        elif self.read_from is not None:  # a value was written in the PDL file, so it must name a file
            read_from = evaluate(self.read_from, context)
            if read_from == '':  # name the expression the author wrote, never a value
                raise ValueError(f'read {self.read_from!r} gave an empty/invalid path')
            content = self._read_file(read_from)
        else:  # `read:` with no value is the only case that asks the user for input
            if not getattr(self.program, 'allow_stdin_read', True):
                raise ValueError('read with no value needs standard input, which is not available in a service')
            message = evaluate(self.message, context) if self.message is not None else DEFAULT_READ_MESSAGE
            if self.multiline:
                print(message)
                content = sys.stdin.read()
            else:
                content = input(message)
        self._handle_execution_contribution(content, context)
        return content

    def _read_file(self, read_from) -> str:
        '''Read a file named in the PDL file, refusing anything outside the program's base_dir'''
        path = self._validate_and_resolve(read_from)
        try:
            return path.read_text(encoding='utf-8')
        except FileNotFoundError:
            raise FileNotFoundError(f'File not found: {path}') from None

class PDLRepeat(PDLObject, PDLStructuredBlock):
    '''
    Repeats its body, and returns the joined result of the iterations.

    At least one stopping rule is required: `until` (checked after each iteration), `while` (checked before each
    iteration), `for` (one iteration per position of the given lists) or `maxIterations`. `until` and `while` are
    expressions that must evaluate to a boolean. `index` names the zero-based iteration counter. `for` values may be
    expressions and every list must have the same length.
    '''

    KEYS = frozenset({'repeat', 'until', 'while', 'for', 'maxIterations', 'index'})
    TRIGGER_KEYS = frozenset({'repeat'})

    def __init__(self, content: Mapping, program):
        self.program = program
        body = content['repeat']
        if isinstance(body, str | list):
            body = {'text': body}  # a bare string or list is shorthand for a `text:` block
        if not isinstance(body, Mapping):
            raise ValueError(f'repeat body must be a mapping, a string or a list, got {body!r}')
        self.body = self.program.dispatcher.handle(body, self.program)
        # A YAML block scalar keeps its trailing newline; the conditions are whole expressions, so ignore it
        self.until = self._strip_condition(content.get('until'))
        self.while_condition = self._strip_condition(content.get('while'))
        self.for_items = content.get('for')
        self.max_iterations = self._strip_condition(content.get('maxIterations'))
        self.index_name = content.get('index')
        stopping_rules = (self.until, self.while_condition, self.for_items, self.max_iterations)
        if all(rule is None for rule in stopping_rules):
            raise ValueError('repeat requires at least one of until, while, for or maxIterations')
        self._get_common_attributes(content)

    @staticmethod
    def _strip_condition(value):
        '''Strip a string condition (`>` / `|` blocks add a trailing newline); leave other values alone'''
        return value.strip() if isinstance(value, str) else value

    def __repr__(self):
        rules = [
            f'UNTIL {self.until}' if self.until is not None else '',
            f'WHILE {self.while_condition}' if self.while_condition is not None else '',
            f'FOR {self.for_items}' if self.for_items is not None else '',
            f'MAX {self.max_iterations}' if self.max_iterations is not None else '',
        ]
        return f'PDLRepeat({self.body} {" ".join(rule for rule in rules if rule)} [{self.descriptive_text()}])'

    def __getitem__(self, index: int):
        return self.body[index]

    def resolve_roles(self, inherited_role: str = 'user'):
        super().resolve_roles(inherited_role)
        if isinstance(self.body, PDLStructuredBlock):
            self.body.resolve_roles(self.role)

    def _evaluate_for_items(self, context: dict) -> dict | None:
        '''Evaluate the `for` lists once, before the loop, and require them to be equally long'''
        if self.for_items is None:
            return None
        items = evaluate(self.for_items, context)
        if not isinstance(items, Mapping):
            raise ValueError(f'repeat for must be a mapping of names to lists, got {items!r}')
        if not items:
            # An empty `for` has no positions; without another rule the loop could never stop
            raise ValueError('repeat for must name at least one list')
        for name, values in items.items():
            if not isinstance(values, list | tuple):
                raise ValueError(f'repeat for value {name!r} must be a list, got {values!r}')
        if len({len(values) for values in items.values()}) > 1:
            raise ValueError(f'repeat for lists must have the same length, got {items!r}')
        return items

    def _condition(self, key: str, expression, context: dict) -> bool:
        '''Evaluate an `until` / `while` expression, which must produce a boolean'''
        value = evaluate(expression, context)
        if not isinstance(value, bool):
            raise ValueError(f'repeat {key} must evaluate to a boolean, got {value!r}')
        return value

    def execute(self, context: Mapping, verbose: bool = False):
        '''
        Executes the provided action repeatedly until a stopping rule is met based on the values in the context.

        The body runs while `while` holds, for every position of `for`, at most `maxIterations` times, and stops as
        soon as `until` becomes true. `index` is bound to the zero-based iteration number at the start of each turn.
        '''
        self._execute_defs(context, verbose)
        for_items = self._evaluate_for_items(context)
        length = len(next(iter(for_items.values()))) if for_items else None
        max_iterations = evaluate(self.max_iterations, context) if self.max_iterations is not None else None
        if max_iterations is not None and (not isinstance(max_iterations, int) or isinstance(max_iterations, bool)):
            raise ValueError(f'repeat maxIterations must be an integer, got {max_iterations!r}')
        results = []
        index = 0
        while True:
            if max_iterations is not None and index >= max_iterations:
                break
            if length is not None and index >= length:
                break
            if self.index_name is not None:
                # Bound before `while` is checked (as in PDL), so `while` can use it; a `while` stop therefore leaves
                # the index of the iteration that did not run
                context[self.index_name] = index
            if self.while_condition is not None and not self._condition('while', self.while_condition, context):
                break
            if for_items:
                for name, values in for_items.items():
                    context[name] = values[index]
            results.append(self.body.execute(context, verbose=verbose))
            index += 1
            if self.until is not None and self._condition('until', self.until, context):
                break
        joined = ''.join(stringify(result) for result in results if result is not None)
        if self.var_def:
            context[self.var_def] = joined
        return joined


class PDLModel(PDLObject, PDLStructuredBlock):
    '''
    Core model class that implements the Model Enhancement Features design pattern.
    This class is designed to be extended to incorporate functionality for evaluating
    prompts against models specified in PDL using accumulated conversational context,
    supporting the Contextual State Management pattern.

    The PDLModel class supports:
    - Chain-of-thought (CoT) prefixes for few-shot learning through the cot_prefix parameter
    - Alpha One reasoning through the alpha_one parameter
    - Draft model support for speculative decoding through the draft_model parameter
    - Model parameter management for sampling strategies (temperature, top-k, top-p, min-p, max_tokens)
    - Context contribution controls to manage conversational state

    This implementation enables flexible, composable AI workflows as described in the project
    documentation and supports the extension-based architecture pattern.
    '''

    default_role = 'assistant'
    inherits_role = False  # a model block is the assistant unless it says otherwise
    MODEL_KEY = 'model'
    TRIGGER_KEYS = frozenset({MODEL_KEY})
    KEYS = frozenset({'model', 'input', 'parameters', 'alpha_one', 'draft_model', 'cot_prefix'})

    def __init_subclass__(cls, **kwargs):
        '''A subclass that renames MODEL_KEY triggers on that key without repeating TRIGGER_KEYS'''
        super().__init_subclass__(**kwargs)
        if 'MODEL_KEY' in cls.__dict__ and 'TRIGGER_KEYS' not in cls.__dict__:
            cls.TRIGGER_KEYS = frozenset({cls.MODEL_KEY})

    def __init__(self, content: Mapping, program):
        self.program = program
        self.model = content[self.MODEL_KEY]
        self.content = content
        self.input = self.program.dispatcher.handle(content['input'], self.program) if 'input' in content else None
        self.parameters = content['parameters'] if 'parameters' in content else {}
        self.alpha_one = content['alpha_one'] if 'alpha_one' in content else {}
        if 'draft_model' in content:
            self.draft_model = content['draft_model']
        else:
            self.draft_model = None
        self.cot_prefix = content['cot_prefix'] if 'cot_prefix' in content else None
        self._get_common_attributes(content)

    def __repr__(self):
        return f'PDLModel({self.model} [{self.descriptive_text()}])'

    def resolve_roles(self, inherited_role: str = 'user'):
        super().resolve_roles(inherited_role)
        if isinstance(self.input, PDLStructuredBlock):
            self.input.resolve_roles('user')  # a model's input always starts from the user

    def execute(self, context: dict, verbose: bool = False):
        self._execute_defs(context, verbose)
        source_phrase = ''
        if self.input:
            source_phrase = f' from {self.input}'
        if verbose:
            logging.debug(f'Executing model: {self.model} using {context}{source_phrase}')
        response = '.. model response ..'
        self._handle_execution_contribution(response, context)
        return response


PDF_READ_MODES = ['PDF_raw_read_ocr', 'PDF_raw_read_txt', 'PDF_filename_ocr', 'PDF_filename_txt']


class PDFRead(PDLObject, PDLStructuredBlock):
    '''
    Class that implements the Multi-Modal Input Processing design pattern by handling
    PDF reading as part of the execution of a PDL program. This class supports the
    four distinct PDF reading modes that enable flexible document processing workflows:
    PDF_raw_read_ocr, PDF_raw_read_txt, PDF_filename_ocr, and PDF_filename_txt.

    The class provides robust PDF processing capabilities including OCR support for scanned
    documents, raw content processing, file path validation, and UploadFile integration
    for web service contexts. It parses and extracts text from PDF documents and contributes
    to the larger operational workflow of the execution of a PDL program, supporting both
    direct text extraction and OCR processing for various document types.

    This implementation exemplifies the Extension-Based Architecture design pattern,
    demonstrating how the ParseDispatcher system allows for extensions to be registered
    and resolved based on content, enabling the capabilities described in the project
    documentation's Extensions section.
    '''

    KEYS = frozenset(PDF_READ_MODES)
    TRIGGER_KEYS = frozenset(PDF_READ_MODES)

    def __init__(self, pdl_block: Mapping, program: PDLObject):
        self.program = program
        self.read_mode = next((mode for mode in PDF_READ_MODES if mode in pdl_block), None)
        self.read_from = pdl_block[self.read_mode]
        self._get_common_attributes(pdl_block)
        self.message = None

    def __repr__(self):
        return f"PDFRead('{self.read_mode}' from '{self.read_from}' [{self.descriptive_text()}])"

    def execute(self, context: dict, verbose: bool = False):
        self._execute_defs(context, verbose)
        via_ocr = self.read_mode in ['PDF_filename_ocr', 'PDF_raw_read_ocr']
        source = self.resolve_references(context)
        if self.read_mode in ['PDF_filename_ocr', 'PDF_filename_txt']:
            if verbose:
                logging.debug(f'Reading PDF content ({self.read_mode}) from filename (in context or given)')
            path = self._validate_and_resolve(source)  # raises before extraction
            file_bytes = path.read_bytes()
        else:
            if verbose:
                logging.debug(f'Reading PDF content ({self.read_mode}) from bytes ({self.read_from}) in context')
            file_bytes = self._pdf_bytes(source)
        content = extract_pdf_text(file_bytes, via_ocr)
        self._handle_execution_contribution(content, context)
        return content

    @staticmethod
    def _pdf_bytes(raw: Any) -> bytes:
        '''
        Coerce a raw PDF source (an upload, bytes or text) into PDF bytes. Raw modes never open a path: a `str` is
        always PDF content, so only `PDF_filename_*` may read a file.
        '''
        if isinstance(raw, UploadFile):
            return raw.file.read()
        if isinstance(raw, bytes | bytearray):
            return bytes(raw)
        return str(raw).encode('utf-8')

    def resolve_references(self, context: dict) -> Any:
        content = resolve_variable_reference(self.read_from, context)
        if content is self.read_from:  # an ordinary value written in the PDL file, so expressions apply
            content = evaluate(content, context)
        return content


class ParseDispatcher:
    '''
    Implements the Extension-Based Architecture design pattern by providing a dispatcher system
    that allows for extensions to be registered and resolved based on content. This class enables
    the core concept that the language of the PDL file can be extended with additional custom
    functionality as described in the project documentation.

    The ParseDispatcher resolves PDL language constructs by checking them against registered
    extension classes in a defined order, enabling the modular extension system that supports
    various PDL capabilities like file reading, PDF processing, prompt templates, and custom
    model types through the PDLModel base class.
    '''

    DISPATCH_RESOLUTION_ORDER = [PDLRead, PDLRepeat, PDLText, PDLModel]

    def __init__(self):
        # An instance list, so registering on one dispatcher (or assigning the attribute) does not change the class
        self.DISPATCH_RESOLUTION_ORDER = list(self.DISPATCH_RESOLUTION_ORDER)

    def register(self, klass, *, before=None, override=False):
        '''
        Add a block class to this dispatcher's resolution order and return it, so calls can be chained.

        A class is identified by its TRIGGER_KEYS: a new class that claims any key another registered class claims
        is a conflict unless `override=True`, which replaces the conflicting class(es) at the first one's position.
        Otherwise `before` inserts the class before a registered class and the default appends it.
        '''
        name = getattr(klass, '__name__', repr(klass))
        if not callable(getattr(klass, 'dispatch_check', None)):
            raise ValueError(f'{name} has no callable dispatch_check and cannot be registered')
        if klass in self.DISPATCH_RESOLUTION_ORDER:
            raise ValueError(f'{name} is already registered')
        trigger_keys = getattr(klass, 'TRIGGER_KEYS', None) or frozenset()
        conflicts = []
        for index, registered in enumerate(self.DISPATCH_RESOLUTION_ORDER):
            shared = trigger_keys & (getattr(registered, 'TRIGGER_KEYS', None) or frozenset())
            if shared:
                conflicts.append((index, registered, shared))
        if conflicts:
            if not override:
                _, first, shared = conflicts[0]
                keys = ', '.join(sorted(shared))
                raise ValueError(
                    f'{name} conflicts with {first.__name__} on TRIGGER_KEYS {keys}; '
                    'register with override=True to replace it'
                )
            # Replace every conflicting class, keeping the position of the first one
            first_index = conflicts[0][0]
            replaced = {registered for _, registered, _ in conflicts}
            self.DISPATCH_RESOLUTION_ORDER = [
                registered for registered in self.DISPATCH_RESOLUTION_ORDER if registered not in replaced
            ]
            self.DISPATCH_RESOLUTION_ORDER.insert(first_index, klass)
            return klass
        if before is not None:
            try:
                index = self.DISPATCH_RESOLUTION_ORDER.index(before)
            except ValueError:
                before_name = getattr(before, '__name__', repr(before))
                raise ValueError(f'cannot insert {name} before {before_name}: it is not registered') from None
            self.DISPATCH_RESOLUTION_ORDER.insert(index, klass)
        else:
            self.DISPATCH_RESOLUTION_ORDER.append(klass)
        return klass

    def handle(self, item: Mapping, program: PDLObject) -> PDLObject:
        '''
        Handle PDL item resolution implementing the Extension-Based Architecture design pattern.

        This method resolves PDL language constructs by checking them against registered
        extension classes in the DISPATCH_RESOLUTION_ORDER, enabling the system's extensibility
        as described in the project documentation's Extensions section.
        '''
        if isinstance(item, str):
            return item
        obj = self.build(item, program)
        if obj is None:
            raise ValueError(f'Unknown block type: {item}')
        return obj

    def build(self, item: Mapping, program: PDLObject) -> PDLObject | None:
        '''Build the block for a mapping, or return None when no registered class claims it'''
        for klass in self.DISPATCH_RESOLUTION_ORDER:
            obj = klass.dispatch_check(item, program)
            if obj is not None:
                validate_block_keys(item, klass)
                return obj
        return None


class PDLProgram(PDLObject, PDLStructuredBlock):
    '''
    A PDL "program" that embodies the core design patterns of Generative Redfoot for creating
    flexible, composable AI workflows. This class implements the Declarative Composition pattern
    by processing blocks or a list of blocks where blocks are expressions or structured blocks.

    The PDLProgram class enables:
    - Contextual State Management: Maintains conversational context through accumulated context
      that can be updated and shared across PDL blocks
    - Declarative Composition: Allows complex workflows to be defined in YAML without complex programming logic
    - Caching and Optimization: Supports both internal and external caching mechanisms through the cache property
    - Extension Resolution: Works with the ParseDispatcher to handle various PDL extension blocks
    - Service Orchestration: Can be executed as part of web services when server configuration is present

    The program maintains the evaluation environment (context) that accumulates conversational state
    as the program executes, supporting the core concept that complex multi-step workflows where each
    step builds on previous results.

    Example:
        >>> import yaml
        >>> program = PDLProgram(yaml.safe_load(PDL))
        >>> print(program.text.content[0])
        PDLRead('What is your query? ' [outputs to context as user])
        >>> print(len(program.text.content))
        2
        >>> print(type(program.text[1]))
        <class 'object_pdl_model.PDLRepeat'>
        >>> print(type(program.text[1].body))
        <class 'object_pdl_model.PDLText'>

        >>> print(len(program.text[1].body))
        2
        >>> print(program.text[1][0])
        PDLModel(google/gemma-2-9b-it [outputs to context, result as assistant])
        >>> print(program.text[1][1])
        PDLRead('Enter a query or say 'quit' to exit' [outputs to context as user -> $question])
        >>> print(program.text[1].until)
        ${ question == 'quit' }


        >>> program = PDLProgram(yaml.safe_load(PDL2))
        >>> len(program.text.content)
        1

        >>> type(program.text.content[0])
        <class 'object_pdl_model.PDLModel'>

        >>> program.text[0].input[0]
        PDLRead( from 'some_file.txt' [outputs to context as user])

        >>> print(program.text[0].input[-1])
        <BLANKLINE>
        Long text.

        >>> program.text[0].parameters
        {'temperature': 0.6, 'min_p': 0.03, 'max_tokens': 600}

        >>> program.execute()
        '.. model response ..'

        >>> program.evaluation_environment
        {'_': [{'role': 'assistant', 'content': '.. model response ..'}]}
    '''

    INTERNAL_CACHE_NAME = '*'
    KEYS = frozenset({'text'})  # the top level also accepts `cache` and `server`, passed as extra keys

    def __init__(self, pdl: dict,
                 dispatcher: ParseDispatcher = None,
                 initial_context: dict = None,
                 base_dir=None,
                 allow_any_path=False):
        validate_block_keys(pdl, PDLProgram, extra_keys=('cache', 'server'))
        if dispatcher is None:
            self.dispatcher = ParseDispatcher()
        else:
            self.dispatcher = dispatcher
        # Relative paths written in the PDL file resolve from here; the CLI passes the PDL file's directory
        self.base_dir = Path(base_dir) if base_dir is not None else Path.cwd()

        #Override to path resolution
        self.allow_any_path = allow_any_path

        self.text = PDLText(pdl, self)
        self.cache = pdl.get('cache')
        self._get_common_attributes(pdl)
        self.evaluation_environment = initial_context if initial_context else {}
        # Runtime wiring, normally set by the CLI: generation backend (generation.py), sampling defaults,
        # cache name -> cache file map, and the internal KV cache state shared by model blocks (cache: '*')
        self.backend = None
        self.defaults = None
        self.cache_lookup = {}
        self.kv_state = None
        self.allow_stdin_read = True  # a service turns this off so `read:` with no value cannot block its worker
        self.resolve_roles()  # the tree is fixed now, so inherit roles once instead of on every run

    def __repr__(self):
        return "PDLProgram('[..]')"

    def resolve_roles(self, inherited_role: str = 'user'):
        super().resolve_roles(inherited_role)
        self.text.resolve_roles(self.role)

    def execute(self, verbose: bool = False):
        if verbose:
            print(f'Executing: {self.description}')
        # The inner PDLText owns the top-level `defs` / `def`, so they take effect exactly once here
        return self.text.execute(self.evaluation_environment, verbose=verbose)
