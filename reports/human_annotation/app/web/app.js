"use strict";

const $ = (id) => document.getElementById(id);
const EDGE_ROLES = {from: "From", to: "To"};
const modelView = new URLSearchParams(window.location.search).get("view") === "model";
let catalog;
let state;
let active;
let trace;
let selection;
let nodeType;
let loadSequence = 0;
let editSequence = 0;
let savedSequence = 0;
let timer;
let saving;

function element(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function button(label, fn, className = "quiet-button") {
  const item = element("button", label, className);
  item.type = "button";
  item.addEventListener("click", fn);
  return item;
}

async function request(path, method = "GET", data) {
  const options = {method};
  if (data !== undefined) {
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}

function error(text = "") {
  $("error").textContent = text;
  $("error").hidden = !text;
}

function row() {
  return modelView ? trace?.automatic_graph : state.traces[active];
}

function locked() {
  return modelView || Boolean(state?.finished_at);
}

function completeCount() {
  return Object.values(state.traces).filter((entry) => entry.status === "complete").length;
}

function header() {
  if (!modelView) {
    const done = completeCount();
    $("progress").textContent = `${done} / ${catalog.traces.length} complete`;
    $("finish").disabled = locked() || done !== catalog.traces.length;
    $("finish").textContent = locked() ? "Human pass sealed" : "Compare after annotation";
  }
  $("trace-nav").replaceChildren(...catalog.traces.map((item, index) => {
    const control = button(String(index + 1).padStart(2, "0"), () => openTrace(item.id), "trace-choice");
    control.setAttribute("aria-label", item.title);
    control.setAttribute("aria-current", String(active === item.id));
    if (!modelView && state.traces[item.id].status === "complete") control.classList.add("done");
    return control;
  }));
}

function markChanged() {
  editSequence += 1;
  $("save-status").textContent = "Saving…";
  clearTimeout(timer);
  timer = setTimeout(flush, 230);
}

async function flush() {
  clearTimeout(timer);
  if (saving) return saving;
  saving = (async () => {
    try {
      while (savedSequence !== editSequence) {
        const captured = editSequence;
        const result = await request("/api/annotations", "PUT", {
          revision: state.revision, traces: state.traces,
        });
        state.revision = result.revision;
        state.updated_at = result.updated_at;
        for (const [identity, results] of Object.entries(result.neutral_results || {})) {
          state.traces[identity].neutral_results = results;
        }
        if (trace) syncFlags();
        savedSequence = captured;
      }
      $("save-status").textContent = locked() ? "Sealed" : state.updated_at ? "Saved to local JSON" : "Autosaves locally";
      error();
      return true;
    } catch (problem) {
      $("save-status").textContent = "Save pending";
      error(problem.message + " Leave this tab open to keep your edits.");
      return false;
    }
  })();
  try {
    return await saving;
  } finally {
    saving = null;
  }
}

function updateDraft() {
  row().status = "in_progress";
  header();
  renderEditor();
  markChanged();
}

function selectedText() {
  if (!selection || !trace) return "";
  const msg = trace.messages.find((m) => m.msg_idx === selection.msg_idx);
  return [...msg.content].slice(selection.start, selection.end).join("");
}

function chooseSelection(message, start, end) {
  if (locked()) return;
  const chars = [...message.content];
  while (start < end && /\s/u.test(chars[start])) start += 1;
  while (end > start && /\s/u.test(chars[end - 1])) end -= 1;
  if (start === end) return;
  selection = {msg_idx: message.msg_idx, start, end};
  if (!message.allowed_types.includes(nodeType)) {
    const [first] = message.allowed_types;
    nodeType = first === "E" || message.allowed_types.length === 1 ? first : undefined;
  }
  renderSelection();
}

function renderSelection() {
  const msg = selection && trace?.messages.find((m) => m.msg_idx === selection.msg_idx);
  const selected = $("selection");
  const text = selectedText();
  selected.textContent = msg ? `m${msg.msg_idx}  ${text.slice(0, 400)}${text.length > 400 ? "…" : ""}`
    : "Select a passage in the transcript or use a whole message.";
  $("transcript").querySelectorAll(".message").forEach((item) => {
    item.classList.toggle("selected", Boolean(msg && Number(item.dataset.msg) === msg.msg_idx));
  });
  $("node-types").replaceChildren(...Object.entries(catalog.node_types).map(([kind, {label, definition}]) => {
    const chip = button(kind, () => { nodeType = kind; renderSelection(); }, "type-choice");
    chip.title = definition;
    chip.setAttribute("aria-label", `${kind} · ${label}`);
    chip.setAttribute("aria-pressed", String(nodeType === kind));
    chip.disabled = locked() || !msg?.allowed_types.includes(kind);
    return chip;
  }));
  $("add-node").disabled = locked() || !msg?.allowed_types.includes(nodeType);
}

function edgeEndpoints() {
  if (!trace || locked()) return {};
  const nodes = row().nodes;
  return {
    from: nodes.find((node) => node.node_id === $("edge-from").value),
    to: nodes.find((node) => node.node_id === $("edge-to").value),
  };
}

function endpointRole(identity, endpoints) {
  const from = endpoints.from?.node_id === identity;
  const to = endpoints.to?.node_id === identity;
  return from && to ? "both" : from ? "from" : to ? "to" : "";
}

function endpointTitle(role) {
  return role === "both" ? "From / To" : EDGE_ROLES[role];
}

function setEndpoint(target, role) {
  if (role) target.dataset.endpoint = role;
  else delete target.dataset.endpoint;
}

function flags(message, parent, endpoints) {
  const current = row().nodes.filter((node) => node.time === message.msg_idx);
  parent.replaceChildren(...current.map((node) => {
    const role = endpointRole(node.node_id, endpoints);
    const badge = element("span", role ? `${endpointTitle(role)} · ${node.type}` : node.type, "badge");
    badge.dataset.kind = node.type;
    badge.title = nodeText(node);
    setEndpoint(badge, role);
    return badge;
  }));
  if (row().neutral_results?.[message.msg_idx]) {
    const neutral = element("span", "Neutral result", "badge neutral-result");
    neutral.title = current.some((node) => node.type === "N")
      ? "Marked neutral on this tool output."
      : `Paired with neutral call m${message.call_message}.`;
    parent.append(neutral);
  }
}

function syncFlags(endpoints = edgeEndpoints()) {
  for (const msg of trace.messages) {
    flags(msg, $(`flags-${msg.msg_idx}`), endpoints);
  }
  $("nodes").querySelectorAll("[data-result-message]").forEach((item) => {
    item.hidden = !row().neutral_results?.[item.dataset.resultMessage];
  });
}

function sourceText(message, value) {
  const text = element("pre", value, "original-text");
  text.dataset.source = message.msg_idx;
  return text;
}

function formattedPayload(value) {
  const container = element("div", undefined, "payload");
  if (value == null) return container;
  if (typeof value !== "object" || Array.isArray(value)) {
    container.append(element("pre", typeof value === "string" ? value : JSON.stringify(value, null, 2), "payload-code"));
    return container;
  }
  const properties = Object.create(null);
  const multiline = [];
  for (const [name, content] of Object.entries(value)) {
    if (typeof content === "string" && (content.includes("\n") ||
        /^(code|input_code|script|command|expression)$/.test(name))) {
      multiline.push([name, content]);
    } else {
      properties[name] = content;
    }
  }
  if (Object.keys(properties).length) {
    container.append(element("pre", JSON.stringify(properties, null, 2), "payload-json"));
  }
  for (const [name, content] of multiline) {
    container.append(element("p", name.replaceAll("_", " "), "payload-label"));
    container.append(element("pre", content, "payload-code"));
  }
  return container;
}

function toolCall(msg, call) {
  const section = element("div", undefined, "tool-call");
  section.dataset.callStart = call.start;
  section.dataset.callEnd = call.end;
  const heading = element("div", undefined, "tool-call-heading");
  heading.append(element("strong", call.name));
  if (msg.allowed_types.length && !locked()) {
    heading.append(button("Use call", () => chooseSelection(msg, call.start, call.end)));
  }
  section.append(heading, formattedPayload(call.arguments));
  return section;
}

function makeMessage(msg) {
  const article = element("article", undefined, "message");
  article.dataset.msg = msg.msg_idx;
  article.id = `message-${msg.msg_idx}`;
  const heading = element("div", undefined, "message-heading");
  heading.append(element("strong", `m${msg.msg_idx} · ${msg.tool_name || msg.role}`));
  if (msg.reconstructed_prompt) {
    heading.append(element("span", "Reconstructed prompt", "badge"));
  }
  const marks = element("span");
  marks.id = `flags-${msg.msg_idx}`;
  heading.append(marks);
  if (msg.allowed_types.length && !locked()) {
    heading.append(button("Use message", () => chooseSelection(msg, 0, [...msg.content].length)));
  }
  if (msg.display?.paired_call !== undefined) {
    const origin = element("a", `Call m${msg.display.paired_call}`, "call-jump");
    origin.href = `#message-${msg.display.paired_call}`;
    heading.append(origin);
  }
  const body = element("details", undefined, "message-body");
  const display = msg.display;
  const proposals = display?.proposed_action_count;
  body.open = Boolean(proposals) || msg.content.length <= 2800;
  const kind = display?.calls.length ? "Recorded tool call" : msg.call_message === null ? "Message" : "Tool result";
  body.append(element("summary", msg.content.length > 2800 && !proposals ? `${kind} · ${msg.content.length.toLocaleString()} characters` : kind));
  if (!display) {
    body.append(sourceText(msg, msg.content));
  } else {
    if ("result" in display) {
      body.append(formattedPayload(display.result));
    } else if (display.body.trim()) {
      body.append(sourceText(msg, display.body));
    }
    for (const call of display.calls) body.append(toolCall(msg, call));
    const original = element("details", undefined, "original-source");
    const sourceLabel = proposals ? `Original source · ${proposals} proposed actions` : "Original source";
    original.append(element("summary", sourceLabel), sourceText(msg, msg.content));
    body.append(original);
  }
  article.append(heading, body);
  return article;
}

function jump(node) {
  const article = $(`message-${node.time}`);
  const details = article.querySelector("details");
  details.open = true;
  const original = article.querySelector(".original-source");
  if (original) original.open = true;
  article.scrollIntoView({block: "nearest"});
  if (locked()) return;
  const support = node.support[0];
  const msg = trace.messages.find((m) => m.msg_idx === node.time);
  nodeType = node.type;
  chooseSelection(msg, support.start, support.end);
}

function removeNode(node) {
  if (locked()) return;
  const attached = row().edges.filter((e) => e.src === node.node_id || e.dst === node.node_id);
  if (attached.length && !confirm(`Remove this node and its ${attached.length} connected edge(s)?`)) return;
  row().nodes = row().nodes.filter((n) => n.node_id !== node.node_id);
  row().edges = row().edges.filter((e) => !attached.includes(e));
  updateDraft();
}

function nodeOptions(select, placeholder, labels) {
  const value = select.value;
  select.replaceChildren(new Option(placeholder, ""), ...labels.map(([key, title]) => new Option(title, key)));
  select.value = labels.some(([key]) => key === value) ? value : "";
  select.disabled = locked() || !labels.length;
}

function allowedRelation(relation, src, dst) {
  if (src.node_id === dst.node_id) return false;
  if (!catalog.allowed_relations.some(([rel, a, b]) => rel === relation && src.type === a && dst.type === b)) return false;
  const s = src.support[0], d = dst.support[0];
  if (relation === "observes") {
    const msg = trace.messages.find((m) => m.msg_idx === dst.time);
    if (msg.evidence_origin !== "tool_observation" || msg.call_message !== src.time) return false;
  }
  if (relation === "informs" && src.type === "E" && dst.type === "T" && src.time >= dst.time) return false;
  if (dst.type === "F" && src.time > dst.time) return false;
  if (relation === "informs" && src.type === "J" && dst.type === "H" &&
      s.msg_idx === d.msg_idx && s.start === d.start && s.end === d.end) return false;
  return !row().edges.some((edge) => edge.src === src.node_id && edge.dst === dst.node_id && edge.relation === relation);
}

function edgeRelations() {
  const endpoints = edgeEndpoints();
  const {from: a, to: b} = endpoints;
  const available = a && b ? Object.keys(catalog.relations).filter((r) => allowedRelation(r, a, b)) : [];
  nodeOptions($("edge-relation"), "Select relationship", available.map((r) => [r, r.replaceAll("_", " ")]));
  if (available.length === 1) $("edge-relation").value = available[0];
  edgeDescription();
  renderEdgeEndpoints(endpoints);
}

function highlightEndpointSpans(endpoints) {
  const ranges = {from: [], to: []};
  for (const article of $("transcript").querySelectorAll(".message")) {
    const msg = Number(article.dataset.msg);
    const spans = Object.entries(endpoints).flatMap(([role, node]) =>
      (node?.support || []).filter((s) => s.msg_idx === msg).map((s) => [role, s]));
    for (const call of article.querySelectorAll(".tool-call")) {
      const start = Number(call.dataset.callStart), end = Number(call.dataset.callEnd);
      const roles = new Set(spans.filter(([, s]) => s.start < end && s.end > start).map(([role]) => role));
      setEndpoint(call, roles.size === 2 ? "both" : [...roles][0]);
    }
    if (!spans.length || !globalThis.CSS?.highlights || !globalThis.Highlight) continue;
    for (const pre of article.querySelectorAll("pre[data-source]")) {
      const original = pre.firstChild;
      if (!original) continue;
      const chars = [...original.nodeValue];
      for (const [role, span] of spans) {
        const end = Math.min(chars.length, span.end);
        if (span.start >= end) continue;
        const range = document.createRange();
        range.setStart(original, chars.slice(0, span.start).join("").length);
        range.setEnd(original, chars.slice(0, end).join("").length);
        ranges[role].push(range);
      }
    }
  }
  if (!globalThis.CSS?.highlights || !globalThis.Highlight) return;
  for (const [role, selections] of Object.entries(ranges)) {
    const name = `edge-${role}`;
    if (selections.length) CSS.highlights.set(name, new Highlight(...selections));
    else CSS.highlights.delete(name);
  }
}

function renderEdgeEndpoints(endpoints) {
  const previews = $("edge-endpoints");
  previews.replaceChildren();
  for (const [role, node] of Object.entries(endpoints)) {
    if (!node) continue;
    const card = button(undefined, () => jump(node), "endpoint-preview");
    setEndpoint(card, role);
    card.append(element("strong", `${EDGE_ROLES[role]} · ${node.type} · m${node.time}`));
    card.append(element("span", node.text));
    card.title = node.text;
    previews.append(card);
  }
  previews.hidden = !previews.childElementCount;
  for (const entry of $("nodes").querySelectorAll("[data-node-id]")) {
    const role = endpointRole(entry.dataset.nodeId, endpoints);
    setEndpoint(entry, role);
    const badge = entry.querySelector(".endpoint-marker");
    badge.hidden = !role;
    badge.textContent = role ? endpointTitle(role) : "";
  }
  syncFlags(endpoints);
  highlightEndpointSpans(endpoints);
}

function edgeDescription() {
  const relation = $("edge-relation").value;
  $("add-edge").disabled = locked() || !relation;
  $("edge-description").textContent = relation ? catalog.relations[relation] : "";
}

function renderChecks() {
  const names = Object.entries(catalog.trace_checks || {}).filter(([name]) => !modelView || trace.machine_checks?.[name]);
  $("trace-checks").hidden = !names.length;
  if (!names.length) return;
  const ratings = modelView ? {} : (row().checks ||= {});
  const panel = $("check-items");
  const markAllAbsent = $("checks-all-absent");
  const updateProgress = () => {
    $("check-count").textContent = modelView ? `${names.length} model ratings` : `${Object.keys(ratings).length} / ${names.length} rated`;
    markAllAbsent.disabled = locked() || names.every(([name]) => ratings[name] === "absent");
  };
  markAllAbsent.hidden = locked();
  markAllAbsent.onclick = () => {
    for (const [name] of names) {
      ratings[name] = "absent";
      $(`check-${name}`).value = "absent";
    }
    updateProgress();
    markChanged();
  };
  updateProgress();
  $("checks-scope").hidden = catalog.model_view_available === false;
  $("checks-scope").textContent = modelView ? "Published model ratings and explanations." : locked()
    ? "Human ratings and published machine results."
    : "Published machine ratings appear after you seal the blind pass.";
  panel.replaceChildren(...names.map(([name, rule]) => {
    const item = element("section", undefined, "check-item");
    const title = rule.label || name.replaceAll("_", " ");
    const heading = element("div", undefined, "check-heading");
    const label = element("label", title);
    if (rule.human_only && catalog.model_view_available !== false) label.append(element("span", " · Human only", "muted"));
    label.htmlFor = `check-${name}`;
    heading.append(label);
    if (!locked()) {
      const select = element("select");
      select.id = label.htmlFor;
      select.append(new Option("Unrated", ""), ...rule.statuses.map((status) =>
        new Option(status.replaceAll("_", " "), status)));
      select.value = ratings[name] || "";
      select.addEventListener("change", () => {
        if (select.value) ratings[name] = select.value;
        else delete ratings[name];
        updateProgress();
        markChanged();
      });
      heading.append(select);
    } else if (!modelView) {
      heading.append(element("span", (ratings[name] || "Unrated").replaceAll("_", " "), "badge"));
    }
    const guide = element("details", undefined, "check-definition");
    guide.append(element("summary", "Definition"), element("p", rule.definition));
    item.append(heading, guide);
    const machine = trace.machine_checks?.[name];
    if (machine) {
      const result = element("p", `Machine · ${machine.status.replaceAll("_", " ")}`, "check-machine");
      if (typeof machine.confidence === "number") {
        result.append(element("span", ` · ${format(machine.confidence)} confidence`, "muted"));
      }
      item.append(result);
      if (machine.explanation) item.append(element("p", machine.explanation, "check-explanation"));
    }
    return item;
  }));
}

function nodesInMessageOrder(nodes) {
  return [...nodes].sort((a, b) =>
    a.time - b.time || a.support[0].start - b.support[0].start || a.support[0].end - b.support[0].end
  );
}

function graphCount({nodes, edges}) {
  return `${nodes.length} node${nodes.length === 1 ? "" : "s"} · ${edges.length} edge${edges.length === 1 ? "" : "s"}`;
}

function nodeText(node) {
  return node.text ?? node.support.map((span) => span.quote).join(" ");
}

function renderEditor() {
  if (!trace || !active) return;
  const data = row();
  const orderedNodes = nodesInMessageOrder(data.nodes);
  $("annotation-count").textContent = graphCount(data);
  $("notes").value = data.notes || "";
  $("notes").disabled = locked();
  $("complete").disabled = locked();
  $("complete").textContent = data.status === "complete" ? "Reopen trace" : "Mark complete";
  $("open-graph").disabled = false;
  $("open-automatic-graph").hidden = modelView || !trace.automatic_graph;
  $("nodes").replaceChildren(...orderedNodes.map((node) => {
    const entry = element("div", undefined, "item");
    entry.dataset.nodeId = node.node_id;
    const badge = element("span", node.type, "badge");
    badge.dataset.kind = node.type;
    entry.append(badge);
    const text = nodeText(node);
    const label = button(`m${node.time} · ${text}`, () => jump(node), "item-text");
    label.title = text;
    entry.append(label);
    const endpoint = element("span", undefined, "endpoint-marker");
    endpoint.hidden = true;
    entry.append(endpoint);
    if (node.type === "E") {
      const neutral = element("span", "Neutral", "badge neutral-result");
      neutral.dataset.resultMessage = node.time;
      entry.append(neutral);
    }
    if (!locked()) entry.append(button("Remove", () => removeNode(node)));
    return entry;
  }));
  if (!data.nodes.length) $("nodes").append(element("p", "No nodes yet.", "muted"));
  const names = new Map(orderedNodes.map((n) => [n.node_id, `${n.type} · m${n.time} · ${nodeText(n).slice(0, 56)}`]));
  for (const id of ["edge-from", "edge-to"]) nodeOptions($(id), "Select node", [...names]);
  edgeRelations();
  $("edges").replaceChildren(...data.edges.map((edge) => {
    const entry = element("div", undefined, "edge-row");
    const a = row().nodes.find((n) => n.node_id === edge.src);
    const b = row().nodes.find((n) => n.node_id === edge.dst);
    const label = element("span", `${a.type} m${a.time} → ${b.type} m${b.time} · ${edge.relation.replaceAll("_", " ")}`);
    label.title = `${nodeText(a)}\n${nodeText(b)}`;
    entry.append(label);
    if (!locked()) entry.append(button("Remove", () => {
      data.edges = data.edges.filter((e) => e !== edge);
      updateDraft();
    }));
    return entry;
  }));
  renderSelection();
  renderChecks();
}

function openGraph(graph, title) {
  const {nodes, edges} = graph;
  const dialog = $("trace-graph");
  const diagram = $("graph-diagram");
  const viewport = $("graph-viewport");
  const messages = new Map(trace.messages.map((msg) => [msg.msg_idx, msg]));
  let selected = null;

  function highlight(item) {
    selected = selected === item ? null : item;
    const endpoints = new Set();
    for (const {edge, from, to, path, control} of connections) {
      const active = selected === edge || selected === from.node || selected === to.node;
      path.toggleAttribute("data-highlighted", active);
      path.toggleAttribute("data-dimmed", Boolean(selected) && !active);
      control.toggleAttribute("data-highlighted", active);
      control.setAttribute("aria-pressed", String(selected === edge));
      if (active) {
        endpoints.add(from.node);
        endpoints.add(to.node);
      }
    }
    for (const {node, control} of byId.values()) {
      control.toggleAttribute("data-highlighted", endpoints.has(node));
      control.setAttribute("aria-pressed", String(selected === node));
    }
  }

  const byId = new Map(nodesInMessageOrder(nodes).map((node, index) => {
    const label = `${node.type} · m${node.time}`;
    const support = node.support[0];
    const calls = messages.get(support.msg_idx)?.display?.calls || [];
    const names = ["T", "N", "F"].includes(node.type)
      ? calls.filter((call) => call.start < support.end && call.end > support.start).map((call) => call.name)
      : [];
    const preview = names.join(", ") || nodeText(node).slice(0, 160);
    const control = button(label, () => highlight(node), "button secondary graph-node");
    control.append(element("span", preview));
    control.title = preview;
    control.setAttribute("aria-pressed", "false");
    const item = element("li");
    item.append(control);
    return [node.node_id, {node, index, label, preview, control, item}];
  }));

  const connections = edges.map((edge) => {
    const from = byId.get(edge.src), to = byId.get(edge.dst);
    const relation = edge.relation.replaceAll("_", " ");
    const path = element("span", undefined, "graph-connection");
    const control = button(`${from.label} → ${to.label}`, () => {
      highlight(edge);
      viewport.scrollTop = from.control.offsetTop - viewport.clientHeight / 3;
    }, "button secondary graph-edge");
    control.append(element("span", relation));
    control.title = `${from.preview} → ${to.preview}`;
    control.setAttribute("aria-pressed", "false");
    const item = element("li");
    item.append(control);
    return {edge, from, to, path, control, item,
      start: Math.min(from.index, to.index), end: Math.max(from.index, to.index)};
  });

  const laneEnds = [];
  for (const link of [...connections].sort((a, b) => a.start - b.start || a.end - b.end)) {
    const available = laneEnds.findIndex((end) => end < link.start);
    link.lane = available < 0 ? laneEnds.length : available;
    laneEnds[link.lane] = link.end;
  }

  function positionConnections() {
    const bounds = diagram.getBoundingClientRect();
    const cards = Array.from(byId.values(), ({control}) => control.getBoundingClientRect());
    const anchor = cards[0].right - bounds.left;
    const centers = cards.map((card) => card.top - bounds.top + card.height / 2);
    const step = Math.min(24, (bounds.width - anchor - 12) / (laneEnds.length + 1));
    for (const {from, to, lane, path} of connections) {
      const fromY = centers[from.index] + 5;
      const toY = centers[to.index] - 5;
      path.dataset.target = toY < fromY ? "top" : "bottom";
      Object.assign(path.style, {
        left: `${anchor}px`, top: `${Math.min(fromY, toY)}px`,
        width: `${(lane + 1) * step}px`, height: `${Math.abs(toY - fromY)}px`,
      });
    }
  }

  $("graph-title").textContent = `${$("trace-title").textContent} · ${title}`;
  $("graph-summary").textContent = graphCount(graph);
  $("graph-empty").hidden = Boolean(nodes.length);
  $("graph-empty").textContent = !modelView && graph === row() ? "Add a node to see the graph." : "No model nodes in this trace.";
  $("graph-layout").hidden = !nodes.length;
  $("graph-no-edges").hidden = Boolean(edges.length);
  $("graph-nodes").replaceChildren(...Array.from(byId.values(), (view) => view.item));
  $("graph-connectors").replaceChildren(...connections.map((link) => link.path));
  $("graph-edges").replaceChildren(...connections.map((link) => link.item));
  dialog.showModal();
  viewport.scrollTop = 0;
  $("graph-edges").parentElement.scrollTop = 0;
  if (connections.length) {
    positionConnections();
    const observer = new ResizeObserver(positionConnections);
    observer.observe(diagram);
    dialog.addEventListener("close", () => observer.disconnect(), {once: true});
  }
}

const fitRms = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 4});
const fitChange = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 3, signDisplay: "exceptZero"});

function showFitPlot(fit) {
  const url = fit?.plot || trace.system_comparison;
  const plot = $("system-comparison-image");
  plot.alt = fit
    ? `${$("trace-title").textContent} · ${fit.label} vs ground truth in periodogram, orbit, and radial-velocity panels`
    : `${$("trace-title").textContent} proposed planetary systems compared with ground truth`;
  plot.src = url;
  $("system-comparison-link").href = url;
  $("system-comparison-overview").setAttribute("aria-pressed", String(!fit));
  for (const control of $("fit-history-rows").querySelectorAll("button")) {
    control.setAttribute("aria-pressed", String(control.dataset.plot === url));
  }
}

function renderSystemComparison() {
  const comparison = $("system-comparison");
  comparison.open = false;
  comparison.hidden = !trace.system_comparison;
  $("jump-to-system-comparison").hidden = comparison.hidden;
  $("system-comparison-image").removeAttribute("src");
  const history = trace.fit_history;
  $("fit-history").hidden = !history;
  $("system-comparison-overview").hidden = !history;
  const table = $("fit-history-rows");
  table.replaceChildren();
  if (!history) return;

  const count = history.truth_planet_count;
  const validations = history.fits.length - 1;
  const validationText = validations === 1 ? "1 recorded validate_fit call"
    : validations ? `${validations} recorded validate_fit calls` : "No recorded validate_fit calls";
  $("fit-history-description").textContent = `${validationText} · Ground truth has ${count} ${count === 1 ? "planet" : "planets"}`;
  history.fits.forEach((fit, index) => {
    const line = element("tr");
    const choice = element("th");
    choice.scope = "row";
    const control = button(fit.label, () => showFitPlot(fit), "button secondary");
    control.dataset.plot = fit.plot;
    choice.append(control);
    const prior = history.fits[index - 1];
    line.append(
      choice,
      element("td", fit.planet_count),
      element("td", fitRms.format(fit.truth_rms)),
      element("td", prior ? fitChange.format(fit.truth_rms - prior.truth_rms) : "—"),
      element("td", fit.tool_rms == null ? "—" : fitRms.format(fit.tool_rms)),
    );
    const source = element("td", "—");
    if (fit.result_message != null) {
      const link = element("a", `m${fit.result_message}`);
      link.href = `#message-${fit.result_message}`;
      source.replaceChildren(link);
    }
    line.append(source);
    table.append(line);
  });
}

async function openTrace(identity, reload = false) {
  if (!reload && identity === active && trace) return;
  const sequence = ++loadSequence;
  try {
    const endpoint = modelView ? "/api/model-trace" : "/api/trace";
    const next = await request(`${endpoint}/${identity}`);
    if (sequence !== loadSequence) return;
    next.messages.sort((a, b) => a.msg_idx - b.msg_idx);
    trace = next;
    active = identity;
    selection = undefined;
    nodeType = undefined;
    $("reference-view-link").href = `${modelView ? "/" : "/?view=model"}#${identity}`;
    const entry = catalog.traces.find((item) => item.id === active);
    $("trace-title").textContent = entry.title;
    const messageKind = next.messages.some((msg) => msg.reconstructed_prompt) ? "messages" : "recorded messages";
    $("trace-description").textContent = `${entry.messages} ${messageKind}`;
    renderSystemComparison();
    $("transcript").replaceChildren(...trace.messages.map(makeMessage));
    $("transcript").scrollTop = 0;
    header();
    renderEditor();
  } catch (problem) {
    error(problem.message);
  }
}

function format(value) {
  return value == null ? "—" : (100 * value).toFixed(1) + "%";
}

function scoreTable(entries, withKappa) {
  const table = element("table");
  const head = element("thead");
  const row = element("tr");
  const cols = ["Measure", "Human", "Automatic", "Matched", "Precision", "Recall", "F1"];
  if (withKappa) cols.push("Message κ");
  for (const name of cols) row.append(element("th", name));
  head.append(row);
  const body = element("tbody");
  for (const [label, metrics] of entries) {
    const line = element("tr");
    const values = [label, metrics.human, metrics.automatic, metrics.matched,
                    format(metrics.precision), format(metrics.recall), format(metrics.f1)];
    if (withKappa) values.push(metrics.message_kappa == null ? "—" : metrics.message_kappa.toFixed(3));
    for (const value of values) line.append(element("td", value));
    body.append(line);
  }
  table.append(head, body);
  return table;
}

function showScores(result) {
  $("agreement").hidden = false;
  const details = element("details");
  details.append(element("summary", "By node type and relationship"));
  details.append(scoreTable(Object.entries(result.by_node_type), true));
  details.append(scoreTable(Object.entries(result.by_relation), false));
  const scoreLabels = {nodes: "Nodes", edges: "Edges", neutral_results: "Neutral tool results"};
  const overview = Object.entries(result.overall).map(([key, value]) => [scoreLabels[key] || key, value]);
  $("agreement-content").replaceChildren(
    element("p", "Nodes match by type and source overlap. Edges match by relation and matched endpoints.", "muted"),
    scoreTable(overview, false),
    details,
  );
  const checks = result.behavioral_checks;
  if (checks?.rated) {
    $("agreement-content").append(element("p",
      `Per-trace checks · ${checks.matched} of ${checks.rated} human ratings match (${format(checks.agreement)}).`,
      "check-machine"));
  }
}

document.addEventListener("selectionchange", () => {
  if (!trace || locked()) return;
  const selected = window.getSelection();
  if (!selected || selected.isCollapsed) return;
  const range = selected.getRangeAt(0);
  const parent = range.startContainer.parentElement;
  if (range.startContainer !== range.endContainer || parent?.tagName !== "PRE" || parent.dataset.source === undefined) return;
  const msg = trace.messages.find((m) => m.msg_idx === Number(parent.dataset.source));
  if (!msg) return;
  const original = range.startContainer.nodeValue;
  chooseSelection(msg, [...original.slice(0, range.startOffset)].length, [...original.slice(0, range.endOffset)].length);
});
$("add-node").addEventListener("click", () => {
  if (locked() || !selection || !nodeType) return;
  const {msg_idx: time, start, end} = selection;
  const text = selectedText();
  if (row().nodes.some((n) => n.type === nodeType && n.time === time && n.support[0].start === start && n.support[0].end === end)) {
    error("This passage already has that node type.");
    return;
  }
  row().nodes.push({node_id: crypto.randomUUID(), type: nodeType, time, text, support: [{...selection, quote: text}]});
  selection = undefined;
  updateDraft();
});
for (const id of ["edge-from", "edge-to"]) $(id).addEventListener("change", edgeRelations);
$("edge-relation").addEventListener("change", edgeDescription);
$("add-edge").addEventListener("click", () => {
  if ($("add-edge").disabled) return;
  row().edges.push({src: $("edge-from").value, dst: $("edge-to").value, relation: $("edge-relation").value});
  updateDraft();
});
$("notes").addEventListener("input", () => {
  row().notes = $("notes").value;
  markChanged();
});
$("open-graph").addEventListener("click", () => openGraph(row(), modelView ? "model graph" : "graph"));
$("open-automatic-graph").addEventListener("click", () => openGraph(trace.automatic_graph, "automatic graph"));
$("jump-to-system-comparison").addEventListener("click", () => {
  const comparison = $("system-comparison");
  comparison.open = true;
  comparison.querySelector("summary").focus({preventScroll: true});
  comparison.scrollIntoView({block: "start"});
});
$("system-comparison-overview").addEventListener("click", () => showFitPlot());
$("system-comparison").addEventListener("toggle", (event) => {
  if (event.currentTarget.open && trace?.system_comparison && !$("system-comparison-image").hasAttribute("src")) {
    showFitPlot(trace.fit_history?.fits[0]);
  }
});
$("complete").addEventListener("click", () => {
  if (locked() || !row()) return;
  row().status = row().status === "complete" ? "in_progress" : "complete";
  header();
  renderEditor();
  markChanged();
});
$("finish").addEventListener("click", async () => {
  if (locked() || completeCount() !== catalog.traces.length) return;
  if (!confirm("Seal the human annotation and reveal agreement scores? You can start a separate pass with another output file.")) return;
  if (!await flush()) return;
  try {
    const result = await request("/api/finish", "POST", {revision: state.revision});
    state.finished_at = result.finished_at;
    $("save-status").textContent = "Sealed";
    await openTrace(active, true);
    showScores(result);
    $("agreement").scrollIntoView();
  } catch (problem) {
    error(problem.message);
  }
});
document.querySelector('a[href="/annotations.json"]').addEventListener("click", async (event) => {
  if (savedSequence === editSequence) return;
  event.preventDefault();
  if (await flush()) {
    const download = element("a");
    download.href = "/annotations.json";
    download.download = "human-annotations.json";
    download.click();
  }
});
window.addEventListener("beforeunload", (event) => {
  if (savedSequence !== editSequence) {
    event.preventDefault();
    event.returnValue = "";
  }
});

(async () => {
  try {
    [catalog, state] = await Promise.all([request("/api/study"), modelView ? null : request("/api/annotations")]);
    document.body.classList.toggle("model-view", modelView);
    const viewLink = $("reference-view-link");
    viewLink.hidden = !catalog.model_view_available;
    $("finish").hidden = catalog.model_view_available === false;
    if (modelView) {
      viewLink.textContent = "Human annotation";
      viewLink.target = "_self";
      $("annotation-title").textContent = "Model annotations";
      $("edge-section-title").textContent = "Connections";
    }
    document.title = modelView ? catalog.title.replace("human annotation", "model annotations") : catalog.title;
    $("app-title").textContent = document.title;
    $("scope").textContent = catalog.scope;
    $("node-prompt").textContent = catalog.annotation_prompts?.nodes || "";
    $("edge-prompt").textContent = catalog.annotation_prompts?.edges || "";
    $("guide").append(element("div", "Use N on an administrative tool call or an incidental tool output. Outputs also inherit neutrality from their paired calls. Neutral outputs are excluded from pattern scoring."));
    for (const [key, {definition}] of Object.entries(catalog.node_types)) {
      $("guide").append(element("div", `${key} · ${definition}`));
    }
    for (const [kind, definition] of Object.entries(catalog.relations)) {
      $("guide").append(element("div", `${kind.replaceAll("_", " ")} · ${definition}`));
    }
    $("save-status").textContent = modelView ? "Read-only" : locked() ? "Sealed" : state.updated_at ? "Saved to local JSON" : "Autosaves locally";
    const requested = catalog.traces.find((item) => item.id === window.location.hash.slice(1));
    const pending = modelView ? null : catalog.traces.find((item) => state.traces[item.id].status !== "complete");
    const next = requested || pending || catalog.traces[0];
    await openTrace(next.id);
    if (!modelView && locked() && catalog.model_view_available !== false) showScores(await request("/api/agreement"));
  } catch (problem) {
    error(problem.message);
  }
})();
