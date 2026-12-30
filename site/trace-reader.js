// Support offsets in the annotation files count Python Unicode code points.
function traceSupportRange(characters, support) {
  const { start, end, quote } = support;
  if (Number.isInteger(start) && Number.isInteger(end) && start >= 0 &&
      start < end && end <= characters.length &&
      (!quote || characters.slice(start, end).join('') === quote)) return [start, end];
  if (typeof quote !== 'string' || !quote) return null;
  const text = characters.join('');
  const at = text.indexOf(quote);
  if (at < 0 || text.indexOf(quote, at + 1) !== -1) return null;
  const offset = Array.from(text.slice(0, at)).length;
  return [offset, offset + Array.from(quote).length];
}

function traceIssues(trace) {
  const messages = trace.messages || [];
  return (trace.checks || []).filter(check => check.status === 'present').map(check => {
    const citations = [];
    function add(index, start, end) {
      if (!citations.some(c => c.index === index && c.start === start && c.end === end)) citations.push({ index, start, end });
    }
    const support = Array.isArray(check.support) && check.support.length ? check.support : (Array.isArray(check.evidence) ? check.evidence : []);
    for (const s of support) {
      const index = s?.msg_idx ?? (/^m\d+$/.test(s?.message_id) ? Number(s.message_id.slice(1)) : null);
      if (!Number.isInteger(index) || !messages[index]) continue;
      const range = traceSupportRange(Array.from(messages[index].content), s);
      if (range) add(index, ...range);
    }
    // Older exports have only prose. A quoted phrase must identify one exact
    // occurrence in the transcript. Short labels and section names are too ambiguous.
    if (!support.length) {
      const explanation = check.explanation || '';
      const excerpts = explanation.matchAll(/"([^"\n]+)"|“([^”\n]+)”|‘([^’\n]+)’|(?:^|\s)'([^'\n]+)'(?=[.,;\s]|$)/g);
      for (const match of excerpts) {
        const quote = match[1] || match[2] || match[3] || match[4];
        const clause = explanation.slice(0, match.index).split(/[.!?\n]/).pop();
        const refs = [...clause.matchAll(/\bm(\d+)\b/gi)];
        const scoped = refs.length === 1 ? Number(refs[0][1]) : null;
        if (quote.trim().split(/\s+/).length < 4 && (scoped === null || quote.trim().length < 6)) continue;
        // A writer may place a comma or period inside the quotation marks.
        // Match the exact words without that punctuation only if the full quote is absent.
        const phrases = [...new Set([quote, quote.replace(/[.,]$/, '')])];
        for (const phrase of phrases) {
          const hits = [];
          for (const [index, m] of messages.entries()) {
            if (scoped !== null && index !== scoped) continue;
            const at = m.content.indexOf(phrase);
            if (at < 0) continue;
            const start = Array.from(m.content.slice(0, at)).length;
            hits.push([index, start, start + Array.from(phrase).length]);
            if (m.content.indexOf(phrase, at + 1) >= 0) hits.push(hits[0]);
            if (hits.length > 1) break;
          }
          if (hits.length === 1) add(...hits[0]);
          if (hits.length) break;
        }
      }
    }
    return { name: check.name, label: check.name.replace(/_/g, ' '), explanation: check.explanation || '', citations };
  });
}

function nodeHref(traceId, nodeId, message) {
  const params = new URLSearchParams({ trace: traceId, node: nodeId });
  if (Number.isInteger(message)) params.set('message', message);
  return '#explainers?' + params;
}

async function copyReaderLink(anchor) {
  try {
    await navigator.clipboard.writeText(anchor.href);
    return true;
  } catch {
    window.prompt('Copy this link', anchor.href);
    return false;
  }
}

function previewLength(text) {
  const firstLines = text.split('\n', 8);
  const end = Math.min(500, firstLines.length > 7 ? firstLines.slice(0, 7).join('\n').length : text.length);
  return Array.from(text.slice(0, end)).length;
}

function readerElement(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

// A native button lays out its text as one box, even with display: inline.
// A passage must be able to share a line with the words on either side.
function passageButton(className) {
  const el = readerElement('span', className);
  el.setAttribute('role', 'button');
  el.tabIndex = 0;
  el.onkeydown = event => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      if (event.key === 'Enter' && !event.repeat) el.click();
    }
  };
  el.onkeyup = event => {
    if (event.key === ' ') {
      event.preventDefault();
      el.click();
    }
  };
  return el;
}

class TraceTranscript extends HTMLElement {
  setTrace(trace, guide, shareable, issues = traceIssues(trace)) {
    this.trace = trace;
    this.shareable = shareable;
    this.closeInspector();
    this.rows = (trace.messages || []).map(message => {
      const text = message.content ?? '';
      const parts = traceCodeParts(message);
      const formatted = parts?.map(part => part.text).join('');
      return { message, parts, chars: Array.from(text), limit: previewLength(text),
        formattedLimit: parts ? previewLength(formatted) : 0, formattedLength: parts ? Array.from(formatted).length : 0,
        nodes: [], ranges: [], issues: [], expanded: false, source: false };
    });
    for (const issue of issues) {
      for (const citation of issue.citations) this.rows[citation.index].issues.push({ ...citation, issue });
    }
    this.byId = new Map((trace.nodes || []).map(node => [node.node_id, node]));
    this.locations = new Map();
    this.edges = new Map();
    for (const edge of trace.edges || []) {
      if (!this.byId.has(edge.src) || !this.byId.has(edge.dst)) continue;
      for (const id of new Set([edge.src, edge.dst])) {
        if (!this.edges.has(id)) this.edges.set(id, []);
        this.edges.get(id).push(edge);
      }
    }
    for (const node of this.byId.values()) {
      for (const support of node.support || []) {
        const row = this.rows[support.msg_idx];
        if (!row) continue;
        if (!row.nodes.includes(node)) row.nodes.push(node);
        if (!this.locations.has(node.node_id)) this.locations.set(node.node_id, support.msg_idx);
        const range = traceSupportRange(row.chars, support);
        if (range) row.ranges.push({ start: range[0], end: range[1], node });
      }
    }
    this.replaceChildren(...this.rows.map((row, i) => this.renderRow(row, i, guide?.notes?.[i])));
    this.current = -1;
    this.updatePosition();
  }

  readingLine(toolbarBottom) {
    return Math.max(toolbarBottom + 12, window.innerHeight * 0.32);
  }

  updatePosition() {
    if (!this.rows?.length || !this.getClientRects().length) return;
    const toolbar = this.closest('[data-explorer]').querySelector('.reader-bar');
    const line = this.readingLine(toolbar.getBoundingClientRect().bottom);
    let lo = 0, hi = this.rows.length;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (this.rows[mid].el.getBoundingClientRect().top <= line) lo = mid + 1;
      else hi = mid;
    }
    const atEnd = window.scrollY > 0 && Math.ceil(window.scrollY + window.innerHeight) >= document.scrollingElement.scrollHeight;
    const index = atEnd ? this.rows.length - 1 : Math.max(0, lo - 1);
    if (index === this.current) return;
    this.rows[this.current]?.el.classList.remove('in-view');
    this.rows[index].el.classList.add('in-view');
    this.current = index;
    this.dispatchEvent(new CustomEvent('reading-position', { bubbles: true, detail: index }));
  }

  guideNote(text) {
    const note = readerElement('p', 'guide-note');
    let last = 0;
    for (const match of text.matchAll(/\[([^\]\n]+)\]\(#([^()\s]+)\)/g)) {
      note.append(text.slice(last, match.index));
      const node = this.byId.get(match[2]);
      const index = this.locations.get(match[2]);
      if (node && (this.shareable || index !== undefined)) {
        const link = readerElement(this.shareable ? 'a' : 'button', 'reader-share', match[1]);
        if (this.shareable) link.href = nodeHref(this.trace.id, node.node_id);
        else link.type = 'button';
        link.onclick = event => {
          if (index !== undefined && (!this.shareable || link.hash === location.hash) &&
              !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
            event.preventDefault();
            this.goTo(index, node);
          }
        };
        note.append(link);
      } else note.append(match[1]);
      last = match.index + match[0].length;
    }
    note.append(text.slice(last));
    return note;
  }

  renderRow(row, index, note) {
    const { message } = row;
    row.index = index;
    row.el = readerElement('article', 'reader-row');
    row.el.id = 'epistemic-message-' + index;
    row.el.tabIndex = -1;
    row.el.dataset.role = message.role;
    const column = readerElement('div', 'reader-message');
    const header = readerElement('h3', 'message-heading');
    const label = 'm' + String(index).padStart(2, '0');
    const number = readerElement(this.shareable ? 'a' : 'span', 'message-id', label);
    if (this.shareable) {
      number.href = '#explainers?' + new URLSearchParams({ trace: this.trace.id, message: index });
      number.setAttribute('aria-label', 'Permalink to message ' + index);
      number.title = 'Permalink to this message';
    }
    header.append(number, readerElement('span', 'message-role', message.role || 'Message'));
    if (message.label) header.append(readerElement('span', 'message-label', message.label));
    if (row.parts) {
      row.sourceToggle = readerElement('button', 'source-toggle', 'Recorded source');
      row.sourceToggle.type = 'button';
      row.sourceToggle.onclick = () => {
        row.source = !row.source;
        this.renderText(row);
      };
      header.append(row.sourceToggle);
    }
    row.body = readerElement('div', 'message-body');
    row.body.id = 'message-body-' + index;
    column.append(header, row.body);
    if (row.chars.length > row.limit || row.formattedLength > row.formattedLimit) {
      row.toggle = readerElement('button', 'reader-expand');
      row.toggle.type = 'button';
      row.toggle.setAttribute('aria-controls', row.body.id);
      row.toggle.onclick = () => {
        const rowTop = row.el.getBoundingClientRect().top;
        const buttonTop = row.toggle.getBoundingClientRect().top;
        const toolbarBottom = this.closest('[data-explorer]').querySelector('.reader-bar').getBoundingClientRect().bottom;
        if (this.inspector && row.el.contains(this.inspector)) this.closeInspector();
        row.expanded = !row.expanded;
        this.renderText(row);
        const bounds = row.el.getBoundingClientRect();
        let target = rowTop;
        if (!row.expanded && rowTop < toolbarBottom) {
          // Pin the control where possible, keeping this message across the
          // reading line even if Show less was pressed near the toolbar.
          const buttonOffset = row.toggle.getBoundingClientRect().top - bounds.top;
          target = Math.max(this.readingLine(toolbarBottom) - bounds.height + 1,
            Math.min(toolbarBottom, buttonTop - buttonOffset));
        }
        window.scrollBy({ top: bounds.top - target, behavior: 'instant' });
        this.updatePosition();
      };
      column.append(row.toggle);
    }
    this.renderText(row);
    row.aside = readerElement('aside', 'message-notes');
    row.aside.setAttribute('aria-label', 'Annotations for message ' + index);
    if (note) row.aside.append(this.guideNote(note));
    row.issueNotes = new Map();
    for (const issue of new Set(row.issues.map(c => c.issue))) {
      const detail = readerElement('details', 'issue-detail');
      const summary = readerElement('summary', '', 'Trace issue · ' + issue.label);
      detail.append(summary, readerElement('p', '', issue.explanation));
      row.issues.filter(c => c.issue === issue).forEach((citation, i, all) => {
        const jump = readerElement('button', 'read-passage', all.length === 1 ? 'Read quoted passage' : 'Read quote ' + (i + 1));
        jump.type = 'button';
        jump.onclick = () => this.goToIssue(citation);
        detail.append(jump);
      });
      row.issueNotes.set(issue.name, detail);
      row.aside.append(detail);
    }
    if (row.nodes.length) {
      const chips = readerElement('div', 'node-chips');
      for (const node of row.nodes) {
        const chip = readerElement('button', 'node-chip', NODE_TYPE_NAMES[node.type] || node.type);
        chip.type = 'button';
        this.bindNodeButton(chip, [node], row);
        chip.append(readerElement('small', '', node.node_id));
        chips.append(chip);
      }
      row.aside.append(chips);
    }
    row.el.append(column, row.aside);
    return row.el;
  }

  citedText(row, from, end, syntax = false, stream = null) {
    const sourceAt = index => stream ? stream.offsets[index] : index;
    const left = sourceAt(from), right = sourceAt(end);
    function displayAt(offset) {
      if (!stream) return offset;
      let low = from, high = end;
      while (low < high) {
        const mid = Math.floor((low + high) / 2);
        if (stream.offsets[mid] < offset) low = mid + 1;
        else high = mid;
      }
      return low;
    }
    const breaks = new Set([from, end]);
    for (const range of [...row.ranges, ...row.issues]) {
      if (range.start < right && range.end > left) {
        breaks.add(displayAt(Math.max(left, range.start)));
        breaks.add(displayAt(Math.min(right, range.end)));
      }
    }
    const positions = [...breaks].sort((a, b) => a - b);
    const fragment = document.createDocumentFragment();
    for (let i = 1; i < positions.length; i++) {
      const start = positions[i - 1];
      const text = (stream?.chars || row.chars).slice(start, positions[i]).join('');
      const contents = syntax ? colorCode(text) : document.createTextNode(text);
      fragment.append(this.markedContents(row, sourceAt(start), sourceAt(positions[i]), contents));
    }
    return fragment;
  }

  markedContents(row, start, end, el) {
    const covers = r => r.start <= start && r.end >= end;
    const nodes = [...new Set(row.ranges.filter(covers).map(r => r.node))];
    const issues = row.issues.filter(covers);
    if (nodes.length) {
      const button = passageButton('passage-mark');
      this.bindNodeButton(button, nodes, row);
      button.append(el);
      if (row.aside?.contains(this.inspector) && nodes.some(n => this.trigger?.traceNodes.includes(n))) {
        button.setAttribute('aria-pressed', 'true');
      }
      el = button;
    }
    if (issues.length) {
      const mark = readerElement('mark', 'issue-mark');
      mark.tabIndex = -1;
      mark.citations = issues;
      mark.title = issues.map(c => 'Trace issue · ' + c.issue.label).join('\n');
      if (!nodes.length) {
        const button = passageButton('issue-passage');
        button.onclick = () => this.openIssue(row, issues[0]);
        button.append(el);
        el = button;
      }
      mark.append(el);
      el = mark;
    }
    return el;
  }

  renderOutput(row, part, limit) {
    const figure = readerElement('figure', 'trace-output');
    if (part.label || part.status) {
      const caption = readerElement('figcaption', '', part.label || 'Output');
      if (part.status) caption.append(readerElement('span', 'output-status', part.status));
      figure.append(caption);
    }
    const cited = (from, to, syntax = false) => part.offsets
      ? this.citedText(row, from, to, syntax, part)
      : this.citedText(row, part.start + from, part.start + to, syntax);
    function content(from, to) {
      if (!part.markdown) return cited(from, to);
      const fragment = document.createDocumentFragment();
      let first = 0, last = part.markdown.length;
      while (first < last) {
        const mid = Math.floor((first + last) / 2);
        if (part.markdown[mid].end <= from) first = mid + 1;
        else last = mid;
      }
      for (let i = first; i < part.markdown.length && part.markdown[i].start < to; i++) {
        const span = part.markdown[i];
        const text = cited(Math.max(from, span.start), Math.min(to, span.end), span.kind === 'block');
        if (span.kind === 'text') fragment.append(text);
        else {
          const el = readerElement('code', span.kind === 'block' ? 'output-fenced-code' : 'trace-inline-code');
          el.append(text);
          fragment.append(el);
        }
      }
      return fragment;
    }
    function consoleText(from, to) {
      if (to <= from) return;
      const pre = readerElement('pre', 'output-text');
      const text = part.chars.slice(from, to).join('');
      if (text.includes('\n') && /\S[ \t]{2,}\S/.test(text)) pre.classList.add('aligned-output');
      pre.append(content(from, to));
      figure.append(pre);
    }
    let cursor = 0;
    for (const grid of part.tables) {
      if (grid.rows[0].end > limit) break;
      consoleText(cursor, grid.start);
      const scroller = readerElement('div', 'output-table-scroll');
      scroller.tabIndex = 0;
      const table = readerElement('table');
      table.setAttribute('aria-label', (row.message.label || 'Tool') + ' output, message ' + row.index);
      function addCells(parent, cells, head) {
        const tr = parent.insertRow();
        for (const [i, cell] of cells.entries()) {
          const rowHeader = !head && i === 0 && grid.header[0].from === grid.header[0].to;
          const el = readerElement(head || rowHeader ? 'th' : 'td');
          if (head || rowHeader) el.scope = head ? 'col' : 'row';
          if (cell.from === cell.to && head && i === 0) el.setAttribute('aria-label', 'Row label');
          if (!head && /\S\s+\S/.test(part.chars.slice(cell.from, cell.to).join(''))) el.className = 'output-text-cell';
          el.append(content(cell.from, cell.to));
          tr.append(el);
        }
      }
      addCells(table.createTHead(), grid.header, true);
      const tbody = table.createTBody();
      for (const data of grid.rows) {
        if (data.end > limit) break;
        addCells(tbody, data.cells, false);
      }
      scroller.append(table);
      figure.append(scroller);
      cursor = Math.min(grid.end, limit);
    }
    consoleText(cursor, limit);
    // One keyboard stop per annotation in an output, even when it covers an entire table.
    const visited = new Set();
    for (const mark of figure.querySelectorAll('.passage-mark')) {
      const key = JSON.stringify(mark.traceNodes.map(n => n.node_id));
      if (visited.has(key)) mark.tabIndex = -1;
      visited.add(key);
    }
    return figure;
  }

  renderText(row) {
    const formatted = row.parts && !row.source;
    const length = formatted ? row.formattedLength : row.chars.length;
    const limit = formatted ? row.formattedLimit : row.limit;
    let remaining = row.expanded ? length : limit;
    const body = document.createDocumentFragment();
    if (formatted) {
      for (const part of row.parts) {
        if (!remaining && part.length) break;
        const n = Math.min(remaining, part.length);
        if (part.kind === 'output') {
          body.append(this.renderOutput(row, part, n));
          remaining -= n;
          continue;
        }
        let contents = part.start === undefined
          ? colorCode(n === part.length ? part.text : Array.from(part.text).slice(0, n).join(''))
          : this.citedText(row, part.start, part.start + n, part.kind === 'block');
        if (part.sourceSpan) contents = this.markedContents(row, ...part.sourceSpan, contents);
        if (part.kind === 'block') {
          const figure = readerElement('figure', 'trace-code');
          const pre = readerElement('pre'), code = readerElement('code');
          code.append(contents);
          pre.append(code);
          figure.append(readerElement('figcaption', '', part.label), pre);
          body.append(figure);
        } else if (part.kind === 'inline') {
          const el = readerElement('code', 'trace-inline-code');
          el.append(contents);
          body.append(el);
        } else body.append(contents);
        remaining -= n;
      }
    } else body.append(this.citedText(row, 0, remaining));
    row.body.replaceChildren(body);
    row.body.classList.toggle('is-folded', length > limit && !row.expanded);
    if (row.sourceToggle) {
      row.sourceToggle.textContent = row.source ? 'Formatted view' : 'Recorded source';
      row.sourceToggle.setAttribute('aria-pressed', String(row.source));
    }
    if (row.toggle) {
      row.toggle.hidden = length <= limit;
      row.toggle.textContent = row.expanded ? 'Show less' : 'Show more';
      row.toggle.setAttribute('aria-expanded', String(row.expanded));
    }
  }

  openIssue(row, citation) {
    const detail = row.issueNotes.get(citation.issue.name);
    detail.open = true;
    detail.querySelector('summary').focus();
  }

  goToIssue(citation, issueName = citation.issue?.name) {
    const row = this.rows[citation.index];
    const stored = row.issues.find(c => c.start === citation.start && c.end === citation.end && (!issueName || c.issue.name === issueName));
    if (stored) row.issueNotes.get(stored.issue.name).open = true;
    const target = () => [...row.body.querySelectorAll('.issue-mark')].find(el =>
      el.citations.some(c => c.start === citation.start && c.end === citation.end));
    this.revealCitation(row, target, citation.end);
  }

  nodeLabel(node) {
    return (NODE_TYPE_NAMES[node.type] || node.type) + ' ' + node.node_id;
  }

  connections(node) {
    return (this.edges?.get(node.node_id) || []).map(edge => {
      const out = edge.src === node.node_id;
      const other = this.byId.get(out ? edge.dst : edge.src);
      const relations = {
        observes: ['Produced', 'Observed in'], informs: ['Informs', 'Informed by'],
        uses: ['Uses', 'Used by'], submitted_as: ['Submitted as', 'Submitted from'],
        updates_to: ['Revised into', 'Revises'], contradicts: ['Contradicts', 'Contradicted by'],
        competes_with: ['Competes with', 'Competes with'],
      };
      let label = relations[edge.relation]?.[out ? 0 : 1] || (out ? 'Outgoing ' : 'Incoming ') + edge.relation;
      // The ontology accepts tests edges in either direction. A judgment motivates a test.
      if (edge.relation === 'tests') {
        if (node.type === 'T') label = other.type === 'J' ? 'Motivated by' : 'Tests';
        else label = node.type === 'J' ? 'Motivates' : 'Tested by';
      }
      const index = this.locations.get(other.node_id);
      return { other, index, out, label, text: label + ' ' + this.nodeLabel(other) + (index === undefined ? '' : ' · m' + index) };
    });
  }

  messageForNode(node, preferred) {
    return this.rows[preferred]?.nodes.includes(node) ? preferred : this.locations.get(node.node_id);
  }

  openFullGraph(node, message) {
    this.dispatchEvent(new CustomEvent('open-node-graph', {
      bubbles: true, detail: { nodeId: node.node_id, message },
    }));
  }

  neighborhood(node, message) {
    const graph = readerElement('div', 'node-neighborhood');
    graph.setAttribute('role', 'group');
    graph.setAttribute('aria-label', 'Graph around ' + this.nodeLabel(node));
    const links = this.connections(node);
    const full = readerElement('button', 'reader-share', 'Open full graph');
    full.type = 'button';
    full.onclick = () => this.openFullGraph(node, message);
    if (!links.length) {
      graph.append(readerElement('p', 'node-description', 'No recorded connections.'), full);
      return graph;
    }

    const badge = n => {
      const el = readerElement('span', 'graph-node-id', n.node_id);
      el.style.setProperty('--node-color', _nr(n.type));
      el.title = this.nodeLabel(n);
      return el;
    };
    const chart = readerElement('div', 'neighborhood-chart');
    const hub = badge(node);
    hub.classList.add('graph-hub');
    const wires = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    wires.setAttribute('aria-hidden', 'true');
    wires.setAttribute('preserveAspectRatio', 'none');
    const neighbors = readerElement('div', 'graph-neighbors');
    chart.append(hub, wires, neighbors);
    graph.append(chart);

    // Keep labels legible at margin width, even on densely connected nodes.
    const pageSize = 6;
    let first = 0;
    const count = readerElement('span');
    count.setAttribute('aria-live', 'polite');
    const previous = readerElement('button', '', 'Previous');
    const next = readerElement('button', '', 'Next');
    if (links.length > pageSize) {
      const nav = readerElement('div', 'graph-paging');
      previous.type = next.type = 'button';
      const turnPage = offset => {
        draw(first + offset);
        neighbors.firstElementChild.focus({ preventScroll: true });
      };
      previous.onclick = () => turnPage(-pageSize);
      next.onclick = () => turnPage(pageSize);
      nav.append(previous, count, next);
      graph.append(nav);
    }
    const draw = start => {
      first = start;
      const page = links.slice(first, first + pageSize);
      const height = page.length * 48;
      wires.setAttribute('viewBox', '0 0 64 ' + height);
      wires.replaceChildren();
      neighbors.replaceChildren();
      page.forEach(({ other, index, label, out, text }, i) => {
        const y = i * 48 + 24;
        const line = document.createElementNS(wires.namespaceURI, 'path');
        const arrow = out ? 'm-11,-4 5,4 -5,4' : 'm-5,-4 -5,4 5,4';
        line.setAttribute('d', `M0,${height / 2} C26,${height / 2} 26,${y} 46,${y} H64 ${arrow}`);
        wires.append(line);
        const target = readerElement('button', 'graph-neighbor');
        target.type = 'button';
        target.setAttribute('aria-label', text);
        target.title = [text, other.text].filter(Boolean).join('\n');
        target.onclick = () => index === undefined ? this.openFullGraph(other, message) : this.goTo(index, other);
        const caption = readerElement('span', 'graph-node-label');
        caption.append(readerElement('span', '', NODE_TYPE_NAMES[other.type] || other.type),
          readerElement('small', '', label + (index === undefined ? '' : ' · m' + index)));
        target.append(badge(other), caption);
        neighbors.append(target);
      });
      previous.disabled = first === 0;
      next.disabled = first + page.length === links.length;
      count.textContent = (first + 1) + '–' + (first + page.length) + ' of ' + links.length;
    };
    draw(0);
    graph.append(full);
    return graph;
  }

  bindNodeButton(button, nodes, row) {
    button.traceNodes = nodes;
    button.setAttribute('aria-pressed', 'false');
    const color = NODE_COLORS[nodes[0].type] || NODE_COLORS.N;
    button.style.setProperty('--node-color', color.ring);
    button.title = 'Show graph for ' + nodes.map(node => this.nodeLabel(node)).join(', ');
    button.onclick = () => this.inspect(nodes, row, button);
  }

  closeInspector() {
    this.inspector?.remove();
    this.inspector = null;
    this.trigger = null;
    this.querySelectorAll(':is(.node-chip, .passage-mark)[aria-pressed="true"]').forEach(button => button.setAttribute('aria-pressed', 'false'));
  }

  inspect(nodes, row, trigger) {
    const closing = this.trigger === trigger;
    this.closeInspector();
    if (closing) return;
    row.el.querySelectorAll('.passage-mark, .node-chip').forEach(button => {
      if (button.traceNodes.some(n => nodes.includes(n))) button.setAttribute('aria-pressed', 'true');
    });
    const panel = readerElement('div', 'connection-note');
    const close = readerElement('button', 'close-inspector', '×');
    close.type = 'button';
    close.setAttribute('aria-label', 'Close node graph');
    const dismiss = () => {
      (trigger.isConnected ? trigger : row.el).focus({ preventScroll: true });
      this.closeInspector();
    };
    close.onclick = dismiss;
    panel.onkeydown = event => { if (event.key === 'Escape') dismiss(); };
    panel.append(close);
    for (const node of nodes) {
      panel.append(readerElement('strong', '', this.nodeLabel(node)));
      if (this.shareable) {
        const link = readerElement('a', 'reader-share node-permalink', 'Copy node link');
        link.href = nodeHref(this.trace.id, node.node_id, row.index);
        link.setAttribute('aria-label', 'Copy link to ' + this.nodeLabel(node));
        link.onclick = async event => {
          if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
          event.preventDefault();
          if (await copyReaderLink(link)) link.textContent = 'Link copied';
        };
        panel.append(link);
      }
      const text = node.text || '';
      panel.append(readerElement('p', 'node-description', text.length > 240 ? text.slice(0, 240) + '…' : text));
      if (row.ranges.some(range => range.node === node)) {
        const read = readerElement('button', 'read-passage', 'Read highlighted passage');
        read.type = 'button';
        read.onclick = () => this.revealPassage(row, node);
        panel.append(read);
      }
      panel.append(this.neighborhood(node, row.index));
    }
    row.aside.append(panel);
    this.trigger = trigger;
    this.inspector = panel;
    // The margin follows the message on small screens and in keyboard order.
    close.focus({ preventScroll: true });
    const bounds = panel.getBoundingClientRect();
    const toolbar = this.closest('[data-explorer]').querySelector('.reader-bar');
    if (bounds.top >= window.innerHeight || bounds.bottom <= toolbar.getBoundingClientRect().bottom) {
      panel.scrollIntoView({ block: 'start', behavior: 'instant' });
    }
  }

  revealPassage(row, node) {
    const range = row.ranges.find(range => range.node === node);
    const marks = () => [...row.body.querySelectorAll('.passage-mark')].filter(mark => mark.traceNodes.includes(node));
    this.revealCitation(row, () => marks()[0], range?.end);
    marks().forEach(mark => mark.setAttribute('aria-pressed', 'true'));
  }

  revealCitation(row, findTarget, end) {
    if (end !== undefined && !row.expanded && row.toggle && !row.toggle.hidden) {
      row.expanded = true;
      this.renderText(row);
    }
    if (end !== undefined && row.parts && !row.source && !findTarget()) {
      row.source = true;
      if (end > row.limit) row.expanded = true;
      this.renderText(row);
    }
    const target = findTarget() || row.el;
    target.scrollIntoView({ block: target === row.el ? 'start' : 'center' });
    target.focus({ preventScroll: true });
  }

  goTo(index, node) {
    const row = this.rows?.[index];
    if (!row) return;
    const chip = node && [...row.aside.querySelectorAll('.node-chip')].find(button => button.traceNodes.includes(node));
    if (chip) {
      if (chip !== this.trigger) this.inspect([node], row, chip);
      this.revealPassage(row, node);
    } else {
      row.el.scrollIntoView({ block: 'start' });
      row.el.focus({ preventScroll: true });
    }
  }
}

customElements.define('trace-transcript', TraceTranscript);
