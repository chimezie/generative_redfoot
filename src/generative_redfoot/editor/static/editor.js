/*
 * Browser side of the Redfoot PDL editor.
 *
 * All knowledge of PDL lives on the server: block definitions come from /api/blocks, and every conversion between
 * the workspace and YAML is a request.  This file wires Blockly to those endpoints and manages the open file.
 */
'use strict';

(async function () {
  const NEW_PROGRAM = 'description: new program\ntext: []\n';
  const element = (id) => document.getElementById(id);

  // The open file.  `baseline` is the YAML of the workspace as opened or saved, to tell whether it has changed.
  const file = {path: null, version: null, comments: false, baseline: null, current: null};
  let workspace;
  let tidy;  // hides a block's empty optional inputs
  const marked = new Set();  // ids of the blocks that carry a problem warning
  let timer;
  let latest = 0;  // numbers conversion requests, so a slow reply cannot overwrite a newer one

  function showStatus(message, isError = false) {
    element('status').textContent = message;
    element('status').classList.toggle('error', isError);
  }

  async function api(url, method = 'GET', body = undefined) {
    const options = {method};
    if (body !== undefined) {
      options.headers = {'Content-Type': 'application/json'};
      options.body = JSON.stringify(body);
    }
    const response = await fetch(url, options);
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(payload.detail || `request failed (${response.status})`);
      Object.assign(error, {status: response.status, blockId: payload.blockId});
      throw error;
    }
    return payload;
  }

  const fileUrl = (path) => `/api/files/${path.split('/').map(encodeURIComponent).join('/')}`;
  const isDirty = () => file.current !== null && file.current !== file.baseline;
  const mayDiscard = () => !isDirty() || window.confirm('Discard the unsaved changes?');

  function showName() {
    element('name').textContent = `${file.path || '(unsaved program)'}${isDirty() ? ' •' : ''}`;
  }

  function focusBlock(blockId) {
    const block = blockId && workspace.getBlockById(blockId);
    if (!block) return;
    workspace.centerOnBlock(blockId);
    Blockly.common.setSelected(block);
  }

  // Puts each problem on its block, where hovering or clicking the warning icon shows it
  function markBlocks(issues) {
    for (const id of marked) workspace.getBlockById(id)?.setWarningText(null, 'issues');
    marked.clear();
    const messages = new Map();
    for (const issue of issues) {
      if (issue.blockId) messages.set(issue.blockId, [...(messages.get(issue.blockId) ?? []), issue.message]);
    }
    for (const [id, texts] of messages) {
      const block = workspace.getBlockById(id);
      if (!block) continue;
      block.setWarningText(texts.join('\n'), 'issues');
      marked.add(id);
    }
  }

  function showIssues(issues) {
    markBlocks(issues);
    const list = element('issues');
    list.replaceChildren();
    for (const issue of issues) {
      const button = document.createElement('button');
      button.className = issue.severity;
      button.textContent = `${issue.path || 'program'}: ${issue.message}`;
      button.addEventListener('click', () => focusBlock(issue.blockId));
      const item = document.createElement('li');
      item.append(button);
      list.append(item);
    }
    if (!issues.length) {
      const item = document.createElement('li');
      item.className = 'none';
      item.textContent = 'None found.';
      list.append(item);
    }
  }

  const saveWorkspace = () => Blockly.serialization.workspaces.save(workspace);

  async function convert() {
    const request = ++latest;
    try {
      const result = await api('/api/to-yaml', 'POST', {workspace: saveWorkspace()});
      if (request !== latest) return;
      file.current = result.text;
      if (file.baseline === null) file.baseline = result.text;
      element('yaml').textContent = result.text;
      showIssues(result.issues);
      if (element('status').classList.contains('error')) showStatus('');  // keep messages such as "Saved"
    } catch (error) {
      if (request !== latest) return;
      file.current = '';  // unconvertible edits still count as changes
      showIssues([{path: '', message: error.message, blockId: error.blockId, severity: 'error'}]);
    }
    showName();
  }

  function scheduleConvert() {
    clearTimeout(timer);
    timer = setTimeout(convert, 300);
  }

  async function show(opened, path) {
    latest += 1;
    clearTimeout(timer);
    showStatus('');
    workspace.clear();
    Blockly.serialization.workspaces.load(opened.workspace, workspace);
    workspace.getAllBlocks(false).forEach(tidy);  // field values arrive after each block's extra state
    workspace.clearUndo();
    workspace.scroll(0, 0);
    Object.assign(file, {path, version: opened.version ?? null, comments: opened.comments, baseline: null,
      current: null});
    showIssues(opened.issues);
    await convert();
    if (!path) file.baseline = '';  // a new program is unsaved from the start
    showName();
  }

  async function listFiles() {
    const result = await api('/api/files');
    const select = element('files');
    select.replaceChildren(...result.files.map((path) => new Option(path, path)));
    if (!result.files.length) select.append(new Option(`no PDL files in ${result.root}`, ''));
    if (file.path) select.value = file.path;
  }

  async function open() {
    const path = element('files').value;
    if (path && mayDiscard()) await show(await api(fileUrl(path)), path);
  }

  async function create() {
    if (mayDiscard()) await show(await api('/api/to-blocks', 'POST', {text: NEW_PROGRAM}), null);
  }

  async function save(asNew) {
    let path = file.path;
    if (asNew || !path) {
      path = window.prompt('Save as (path relative to the editor root, ending .pdl):', path || 'program.pdl');
      if (!path) return;
    }
    const version = path === file.path ? file.version : null;
    if (file.comments && isDirty() &&
        !window.confirm('The opened file has YAML comments, which saving will drop. Save anyway?')) return;
    const result = await api(fileUrl(path), 'PUT', {workspace: saveWorkspace(), version});
    Object.assign(file, {path, version: result.version, baseline: result.text, current: result.text,
      comments: file.comments && !result.written});
    element('yaml').textContent = result.text;
    showIssues(result.issues);
    await listFiles();
    showName();
    scheduleConvert();  // picks up anything edited while the save was in flight
    showStatus(result.written ? `Saved ${path}` : 'No changes to save');
  }

  // Runs a toolbar action, reporting its failure instead of losing it
  const action = (run) => async () => {
    try {
      await run();
    } catch (error) {
      showStatus(error.message, true);
      focusBlock(error.blockId);
    }
  };

  async function start() {
    const catalogue = await api('/api/blocks');
    registerFieldMultilineInput();
    tidy = PdlBlocks.define(catalogue);
    workspace = Blockly.inject('workspace', {
      toolbox: catalogue.toolbox,
      media: '/static/vendor/blockly/media/',
      maxInstances: {[catalogue.programType]: 1},
      trashcan: true,
      comments: false,  // block comments would not be written to the YAML
      move: {scrollbars: true, drag: true, wheel: true},
      zoom: {controls: true, startScale: 0.85},
    });
    workspace.addChangeListener(Blockly.Events.disableOrphans);
    workspace.addChangeListener((event) => {
      if (event.type === Blockly.Events.BLOCK_CREATE) {  // also pasted, duplicated and restored blocks
        for (const id of event.ids) {
          const block = workspace.getBlockById(id);
          if (block) tidy(block);
        }
      }
      if (event.type === Blockly.Events.BLOCK_CHANGE && event.element === 'field') {
        workspace.getBlockById(event.blockId)?.setWarningText(null, 'rows');  // the user acted on the hint
      }
      if (!event.isUiEvent) scheduleConvert();
    });
    new ResizeObserver(() => Blockly.svgResize(workspace)).observe(element('workspace'));

    element('open').addEventListener('click', action(open));
    element('new').addEventListener('click', action(create));
    element('save').addEventListener('click', action(() => save(false)));
    element('save-as').addEventListener('click', action(() => save(true)));
    element('toggle-yaml').addEventListener('click', (event) => {
      const side = element('side');
      side.hidden = !side.hidden;
      event.target.setAttribute('aria-pressed', String(!side.hidden));
    });
    window.addEventListener('beforeunload', (event) => {
      if (isDirty()) event.preventDefault();
    });

    await listFiles();
    await show(await api('/api/to-blocks', 'POST', {text: NEW_PROGRAM}), null);
    file.baseline = file.current;  // the untouched starting program is nothing to lose
    showName();
  }

  await action(start)();
})();
