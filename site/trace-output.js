// Format recorded tool results. The offsets on decoded streams map each displayed
// Unicode character boundary back to its position in the serialized message.
function streamOffsets(token, start) {
  const offsets = [start + 1];
  let pos = 1, raw = start + 1;
  for (const character of JSON.parse(token)) {
    let units = character.length;
    while (units > 0) {
      if (token[pos] === '\\') {
        const width = token[pos + 1] === 'u' ? 6 : 2;
        pos += width;
        raw += width;
        units--;
      } else {
        const width = token.codePointAt(pos) > 0xffff ? 2 : 1;
        pos += width;
        raw++;
        units -= width;
      }
    }
    offsets.push(raw);
  }
  return offsets;
}

// Keep the recorded numeric and string literals, including trailing zeros and
// integers beyond JavaScript's safe range. Only the layout between tokens changes.
function indentOutputJson(tokens) {
  let depth = 0, previous = '';
  const parts = [];
  for (const [token] of tokens) {
    const close = token === '}' || token === ']';
    const afterOpen = previous === '{' || previous === '[';
    if (close) depth--;
    if ((close && !afterOpen) || (!close && afterOpen) || previous === ',') {
      parts.push('\n', '  '.repeat(Math.min(depth, 32)));
    } else if (previous === ':') parts.push(' ');
    parts.push(token);
    if (token === '{' || token === '[') depth++;
    previous = token;
  }
  return parts.join('');
}

function traceOutputParts(main) {
  const literal = { kind: 'output', text: main, start: 0, label: main ? '' : 'No output' };
  const data = /^\s*[\[{]/.test(main) ? parseTraceJson(main) : undefined;
  let parts = [literal];
  if (data && typeof data === 'object') {
    const tokens = [...main.matchAll(/"(?:\\.|[^"\\])*"|[{}\[\],:]|[^\s"{}\[\],:]+/gu)];
    const streams = ['output', 'stdout', 'stderr'].filter(key => typeof data[key] === 'string');
    const statusKeys = ['exit_code', 'return_code', 'timed_out', 'truncated', 'success', 'backend'];
    const keys = Object.keys(data);
    const isProcess = streams.length && statusKeys.some(key => Object.hasOwn(data, key)) &&
      keys.every(key => streams.includes(key) || (statusKeys.includes(key) && typeof data[key] !== 'object')) &&
      tokens.filter(token => token[0] === ':').length === keys.length;
    if (isProcess) {
      const status = [];
      const exit = data.exit_code ?? data.return_code;
      if (exit != null) status.push('Exit ' + exit);
      if (data.success === false || (data.success === true && exit == null)) status.push(data.success ? 'Succeeded' : 'Failed');
      if (data.timed_out) status.push('Timed out');
      if (data.truncated) status.push('Output truncated');
      if (data.backend) status.push(String(data.backend));
      parts = [];
      for (let i = 0; i + 2 < tokens.length; i++) {
        if (tokens[i + 1][0] !== ':' || !tokens[i][0].startsWith('"')) continue;
        const key = JSON.parse(tokens[i][0]);
        if (!streams.includes(key) || data[key] === '') continue;
        const token = tokens[i + 2];
        const label = { output: 'Output', stdout: 'Standard output', stderr: 'Standard error' }[key];
        parts.push({ kind: 'output', text: data[key], label,
          offsets: streamOffsets(token[0], Array.from(main.slice(0, token.index)).length) });
      }
      if (!parts.length) parts.push({ kind: 'output', text: '', label: 'No output' });
      parts[0].status = status.join(' · ');
    } else {
      const pretty = indentOutputJson(tokens);
      parts = [pretty === main.trim()
        ? { kind: 'block', label: 'JSON result', text: pretty, start: Array.from(main.slice(0, main.indexOf(pretty))).length }
        : { kind: 'block', label: 'JSON result', text: pretty, sourceSpan: [0, Array.from(main).length] }];
    }
  }
  for (const part of parts) {
    part.chars = Array.from(part.text);
    part.length = part.chars.length;
    if (part.kind === 'output') {
      if (/`|~~~/.test(part.text)) {
        const spans = traceMarkdownParts(part.text);
        if (spans.some(span => span.kind !== 'text')) {
          part.markdown = spans.map(span => ({ ...span, end: span.start + Array.from(span.text).length }));
        }
      }
      part.tables = outputTables(part.text).filter(table =>
        !part.markdown?.some(span => span.kind === 'block' && table.start < span.end && table.end > span.start));
    }
  }
  return parts;
}

// Only promote a rectangular, labeled run of rows. Other console layouts keep
// their original spacing. Every cell retains its span for annotation highlighting.
function outputTables(text) {
  let offset = 0;
  const lines = text.split('\n').map(line => {
    const start = offset;
    offset += Array.from(line).length + 1;
    return { line: line.replace(/\r$/, ''), start, end: offset - 1 };
  });
  function cells({ line, start }, pattern) {
    let cursor = 0, column = start;
    return [...line.matchAll(pattern)].map(match => {
      column += Array.from(line.slice(cursor, match.index)).length;
      const from = column;
      column += Array.from(match[0]).length;
      cursor = match.index + match[0].length;
      return { from, to: column };
    });
  }
  function delimitedCells({ line, start }, delimiter) {
    const pipe = delimiter === '|';
    if (pipe && (!/^\s*\|.*\|\s*$/.test(line) || line.includes('\\|'))) return [];
    const fields = line.split(delimiter);
    let at = start;
    const spans = fields.map(field => {
      const from = at + Array.from(field.slice(0, field.length - field.trimStart().length)).length;
      at += Array.from(field).length + 1;
      return { from, to: from + Array.from(field.trim()).length };
    });
    return pipe ? spans.slice(1, -1) : spans;
  }
  const tables = [];
  for (let i = 0; i + 2 < lines.length; i++) {
    const first = lines[i];
    const isMarkdown = /^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$/.test(lines[i + 1].line);
    const delimiter = isMarkdown ? '|' : first.line.includes('\t') ? '\t' : null;
    if (delimiter === '\t' && !first.line.split('\t').some(field => /^\s*\p{L}/u.test(field))) continue;
    if (!delimiter) {
      if (!/\S {2,}\S/.test(first.line) || !/\p{L}/u.test(first.line)) continue;
      if (i && lines[i - 1].line.trim() && tables.at(-1)?.end !== first.start) continue;
    }
    const header = delimiter ? delimitedCells(first, delimiter) : cells(first, /\S+(?: \S+)*/g);
    if (header.length < 2) continue;
    if (isMarkdown && delimitedCells(lines[i + 1], '|').length !== header.length) continue;
    const rows = [];
    let width;
    for (let j = i + (isMarkdown ? 2 : 1); j < lines.length; j++) {
      const line = lines[j];
      if (!delimiter && !/(?:^|\s)[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?(?:\s|$)/i.test(line.line)) break;
      const values = delimiter ? delimitedCells(line, delimiter) : cells(line, /\S+/g);
      if (!rows.length) {
        width = values.length;
        const hasIndex = !delimiter && width === header.length + 1 && /^\s/.test(first.line);
        if (width !== header.length && !hasIndex) break;
      }
      if (values.length !== width) break;
      rows.push({ cells: values, end: line.end });
    }
    if (rows.length < (isMarkdown ? 1 : 2)) continue;
    if (width > header.length) header.unshift({ from: first.start, to: first.start });
    i += rows.length + (isMarkdown ? 1 : 0);
    tables.push({ start: first.start, header, rows, end: Math.min(lines[i].end + 1, offset - 1) });
  }
  return tables;
}
