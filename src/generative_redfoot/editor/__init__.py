'''
A block-based editor for the PDL subset that Generative Redfoot interprets.

A PDL file is shown as a Blockly workspace: one `pdl_program` root block whose statement stacks are the program's
lists.  YAML stays the file format and Blockly's JSON serialization is the workspace state; the two are converted
here, in Python, so that any web layer (or a command line) can share one tested implementation.

- `specs`: which Blockly block stands for which PDL block, and the Blockly definitions and toolbox built from that
- `convert`: YAML <-> workspace state
- `validate`: the interpreter's own parse-time checks, mapped back to blocks

Nothing here runs a model, reads a prompt file or opens a PDF.
'''
