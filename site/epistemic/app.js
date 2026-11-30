'use strict';

const byId = id => document.getElementById(id);
const messageList = byId('messages');
const checks = byId('checks');
const graph = byId('graph');
const loadStatus = byId('load-status');
const traceSelect = byId('trace-select');
const nodeTypes = {
  H: 'Hypothesis', T: 'Test', E: 'Evidence', J: 'Judgment',
  C: 'Commitment', N: 'Neutral', F: 'Final answer',
};

function element(tag, content, className) {
  const item = document.createElement(tag);
  if (content !== undefined) item.textContent = content;
  if (className) item.className = className;
  return item;
}

function detail(title, status) {
  const item = element('details');
  const summary = element('summary', title);
  if (status) summary.append(element('span', status, `status ${status}`));
  item.append(summary);
  return item;
}

function addSupport(item, support = []) {
  for (const {msg_idx: index, quote, start, end} of support) {
    const span = Number.isInteger(start) && Number.isInteger(end) ? ` · chars ${start}–${end}` : '';
    const jump = element('button', `m${index}${span}`, 'anchor');
    jump.type = 'button';
    jump.addEventListener('click', () => {
      const target = messageList.children[index];
      if (target) {
        target.focus({preventScroll: true});
        messageList.scrollTop += target.getBoundingClientRect().top - messageList.getBoundingClientRect().top;
      }
    });
    item.append(jump, element('blockquote', quote, 'quote'));
  }
}

function renderMessages(messages, title) {
  byId('messages-title').textContent = title;
  messageList.replaceChildren(...messages.map(({role, content, label}, index) => {
    const message = element('li', undefined, 'message');
    message.tabIndex = -1;
    message.append(element('header', `m${index} · ${role}${label ? ` · ${label}` : ''}`), element('p', content));
    return message;
  }));
  messageList.scrollTop = 0;
}

let currentTrace;
function renderTrace(trace) {
  currentTrace = trace;
  const {id, nodes, edges, checks: traceChecks, metadata} = trace;
  byId('trace-title').textContent = `Trace ${id}`;
  byId('trace-context').textContent = [metadata.environment, metadata.task_id, metadata.model, metadata.agent,
    metadata.level, metadata.trial === '' ? '' : `trial ${metadata.trial}`].filter(Boolean).join(' · ');
  showMessagesForView();

  checks.replaceChildren(...traceChecks.map(({name, status, explanation}) => {
    const item = detail(name.replaceAll('_', ' '), status);
    item.open = status === 'present';
    item.append(element('p', explanation || 'No explanation was recorded for this check.'));
    return item;
  }));
  checks.scrollTop = 0;

  if (nodes === null) {
    graph.replaceChildren(element('p', 'A completed graph is unavailable for this trace.'));
    return;
  }
  graph.replaceChildren(element('p', `${nodes.length} nodes · ${edges.length} relationships`));
  const edgesBySource = new Map();
  for (const edge of edges) {
    if (!edgesBySource.has(edge.src)) edgesBySource.set(edge.src, []);
    edgesBySource.get(edge.src).push(edge);
  }
  for (const node of nodes) {
    const item = detail(`${nodeTypes[node.type] || node.type} · ${node.node_id}`);
    item.append(element('p', node.text));
    addSupport(item, node.support);
    for (const edge of edgesBySource.get(node.node_id) || []) {
      item.append(element('p', `${edge.src} → ${edge.relation} → ${edge.dst}`, 'links'));
      addSupport(item, edge.support);
    }
    graph.append(item);
  }
  graph.scrollTop = 0;
}

function showMessagesForView() {
  const graphMessages = !graph.hidden && currentTrace.graph_messages;
  renderMessages(graphMessages || currentTrace.messages, graphMessages ? 'Graph conversation' : 'Normalized messages');
}

function setView(showGraph) {
  if (showGraph === !graph.hidden) return;
  graph.hidden = !showGraph;
  checks.hidden = showGraph;
  byId('show-graph').setAttribute('aria-pressed', String(showGraph));
  byId('show-checks').setAttribute('aria-pressed', String(!showGraph));
  if (currentTrace?.graph_messages) showMessagesForView();
}

byId('show-graph').addEventListener('click', () => setView(true));
byId('show-checks').addEventListener('click', () => setView(false));

let requestedTrace;
async function openTrace(id) {
  requestedTrace = id;
  loadStatus.textContent = 'Loading trace…';
  try {
    const response = await fetch(`api/traces/${encodeURIComponent(id)}`);
    if (!response.ok) throw new Error('The trace could not be loaded.');
    const trace = await response.json();
    if (requestedTrace !== id) return;
    renderTrace(trace);
    loadStatus.textContent = '';
    const url = new URL(location.href);
    url.searchParams.set('trace', id);
    history.replaceState(null, '', url);
  } catch (error) {
    if (requestedTrace === id) loadStatus.textContent = error.message;
  }
}

async function loadLocalCatalog() {
  let rows;
  try {
    const response = await fetch('api/catalog');
    if (!response.ok) throw new Error('Could not load checkpoint catalog.');
    rows = await response.json();
  } catch (error) {
    loadStatus.textContent = error.message;
    return;
  }
  const form = byId('trace-picker');
  const query = byId('query');
  const withGraph = byId('with-graph');
  const withEvidence = byId('with-evidence');
  const urlId = new URLSearchParams(location.search).get('trace');
  const bookmarked = rows.find(row => row.id === urlId);
  if (bookmarked) query.value = bookmarked.id;

  function updateChoices() {
    const search = query.value.trim().toLowerCase();
    const matches = rows.filter(row => (!withGraph.checked || row.has_graph)
      && (!withEvidence.checked || row.has_evidence)
      && [row.id, row.environment, row.task_id, row.model].some(value => String(value).toLowerCase().includes(search)));
    traceSelect.replaceChildren(new Option('Select a trace', ''));
    for (const row of matches.slice(0, 100)) {
      traceSelect.add(new Option(`${row.environment} · ${row.task_id} · ${row.id}`, row.id));
    }
    traceSelect.value = [...traceSelect.options].some(option => option.value === requestedTrace) ? requestedTrace : '';
    byId('match-count').textContent = matches.length > 100
      ? `${matches.length} matches · refine search to see more`
      : `${matches.length} matching traces`;
  }

  form.hidden = false;
  form.addEventListener('submit', event => event.preventDefault());
  form.addEventListener('input', event => {
    if (event.target !== traceSelect) updateChoices();
  });
  traceSelect.addEventListener('change', () => {
    if (traceSelect.value) openTrace(traceSelect.value);
  });
  updateChoices();
  const initial = bookmarked || rows.find(row => row.has_graph && row.has_evidence) || rows[0];
  if (initial) {
    openTrace(initial.id);
    updateChoices();
  } else {
    loadStatus.textContent = 'This checkpoint has no traces.';
  }
}

loadLocalCatalog();
