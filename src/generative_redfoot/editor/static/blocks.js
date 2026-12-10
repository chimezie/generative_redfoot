/*
 * The editor's additions to every Blockly block: the server's bookkeeping, name / value rows for mappings such as
 * `parameters`, and hiding of optional inputs.  Which blocks have rows or optional inputs comes from /api/blocks.
 * The `_extra` rows (keys a block has no field for) have a header but no whole-value field, so `getField(key)` is
 * null for them.  Placeholders keep the YAML they stand for in their extraState, which this mutator saves as is.
 */
'use strict';

const PdlBlocks = (function () {
  const MUTATOR = 'pdl_block';
  const icon = (path) => 'data:image/svg+xml,' + encodeURIComponent(
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><circle cx="8" cy="8" r="7.5" fill="#fff" ' +
      `fill-opacity=".9"/><path d="${path}" stroke="#222" stroke-width="2" fill="none"/></svg>`);
  const ADD = icon('M4 8h8M8 4v8');
  const REMOVE = icon('M4 8h8');
  const MORE = icon('M4 6l4 4 4-4');
  const LESS = icon('M4 10l4-4 4 4');

  const rowField = (key, index, part) => `${key}:${index}:${part}`;
  const rowInput = (key, index) => `ENTRY:${key}:${index}`;
  const rowCount = (block, key) => block.pdlState?.rows?.[key] ?? 0;

  function button(image, label, onClick) {
    return new Blockly.FieldImage(image, 16, 16, label, (field) => {
      const block = field.getSourceBlock();
      if (!block.isInFlyout) onClick(block);
    });
  }

  function readRows(block, key) {
    return Array.from({length: rowCount(block, key)}, (_, index) =>
      ['k', 'v'].map((part) => block.getFieldValue(rowField(key, index, part)) ?? ''));
  }

  // Rebuilds the row inputs of one key, placed directly after the key's own row
  function buildRows(block, key, values) {
    for (let index = 0; block.getInput(rowInput(key, index)); index++) block.removeInput(rowInput(key, index));
    const position = block.inputList.findIndex((input) => input.name === `ROW:${key}`);
    const following = block.inputList[position + 1]?.name;
    for (let index = 0; index < rowCount(block, key); index++) {
      const input = block.appendDummyInput(rowInput(key, index))
          .appendField('   ')
          .appendField(new Blockly.FieldTextInput(values?.[index]?.[0] ?? ''), rowField(key, index, 'k'))
          .appendField(':')
          .appendField(new Blockly.FieldTextInput(values?.[index]?.[1] ?? ''), rowField(key, index, 'v'))
          .appendField(button(REMOVE, `remove ${key} row`, (source) => removeRow(source, key, index)));
      if (following) block.moveInputBefore(input.name, following);
    }
    // With rows, the key's single YAML field has no meaning
    const whole = block.getField(key);
    if (whole) whole.setVisible(rowCount(block, key) === 0);
  }

  // The state recorded for undo includes the typed values, which ordinary serialization keeps in the fields
  function snapshot(block) {
    const rows = block.pdlState?.rows ?? {};
    const values = Object.fromEntries(Object.keys(rows).map((key) => [key, readRows(block, key)]));
    return JSON.stringify({state: block.pdlState ?? null, values});
  }

  function setRows(block, key, values) {
    const before = snapshot(block);
    block.pdlState = {...block.pdlState, rows: {...block.pdlState?.rows, [key]: values.length}};
    buildRows(block, key, values);
    Blockly.Events.fire(new Blockly.Events.BlockChange(block, 'mutation', null, before, snapshot(block)));
    block.queueRender();
  }

  function addRow(block, key) {
    // A value typed as a whole (an expression, `{}`) would be hidden by the first row, so keep it instead
    if (!rowCount(block, key) && block.getFieldValue(key)) {
      block.setWarningText(`Clear the ${key} field before adding rows to it.`, 'rows');
      return;
    }
    block.setWarningText(null, 'rows');
    setRows(block, key, [...readRows(block, key), ['', '']]);
  }

  function removeRow(block, key, index) {
    setRows(block, key, readRows(block, key).filter((_, i) => i !== index));
  }

  function hasContent(block, input) {
    if (input.connection) return Boolean(input.connection.targetBlock());
    const key = input.name.slice('ROW:'.length);
    return rowCount(block, key) > 0 || input.fieldRow.some((field) => field.name === key && field.getValue() !== '');
  }

  // Shows an optional input only when it holds something or the block is expanded
  function refresh(block, optional) {
    let hidden = false;
    for (const name of optional[block.type] ?? []) {
      const input = block.getInput(name);
      if (!input) continue;
      const visible = Boolean(block.pdlExpanded) || hasContent(block, input);
      hidden ||= !visible;
      if (input.isVisible() !== visible) input.setVisible(visible);
      // Showing an input shows all its fields again, so re-hide the whole-value field of a key with rows
      const key = name.slice('ROW:'.length);
      if (visible && rowCount(block, key)) block.getField(key)?.setVisible(false);
    }
    block.getField('TOGGLE')?.setValue(block.pdlExpanded ? LESS : MORE);
    if (block.rendered) block.queueRender();
    return hidden;
  }

  // Registers the block definitions from the server; returns a function that tidies one block
  function define(catalogue) {
    const {rows, optional} = catalogue;
    const tidy = (block) => refresh(block, optional);
    Blockly.Extensions.registerMutator(MUTATOR, {
      saveExtraState() { return this.pdlState ?? null; },
      loadExtraState(saved) {
        const undo = saved && 'values' in saved;  // a state recorded by `snapshot`
        this.pdlState = undo ? saved.state : saved;
        for (const key of rows[this.type] ?? []) buildRows(this, key, undo ? saved.values[key] : undefined);
        tidy(this);
      },
    }, function () {
      for (const key of rows[this.type] ?? []) {
        this.getInput(`ROW:${key}`).appendField(button(ADD, `add ${key} row`, (block) => addRow(block, key)));
      }
      if (optional[this.type]?.length) {
        this.inputList[0].appendField(button(MORE, 'show or hide empty fields', (block) => {
          block.pdlExpanded = !block.pdlExpanded;
          tidy(block);
        }), 'TOGGLE');
        tidy(this);
      }
    });
    Blockly.common.defineBlocksWithJsonArray(
        catalogue.blocks.map((definition) => ({...definition, mutator: MUTATOR})));
    return tidy;
  }

  return {define};
})();
