// Literal parts retain their offsets in the recorded message. Decoded tool arguments
// are a reading view; citations inside the original JSON can always open its source.
function parseTraceJson(value) {
  if (typeof value !== 'string') return value;
  try { return JSON.parse(value); } catch { return undefined; }
}

function toolCode(name, args) {
  if (!args || typeof args !== 'object') return null;
  let language = 'JSON', text;
  if (typeof args.input_code === 'string') {
    language = 'Python'; text = args.input_code;
  } else if (typeof args.command === 'string') {
    language = 'Shell'; text = args.command;
  } else if (typeof args.content === 'string' && typeof (args.path ?? args.file_path) === 'string') {
    language = args.path ?? args.file_path; text = args.content;
  }
  return { kind: 'block', label: [name, language].filter(Boolean).join(' · '),
    text: text ?? JSON.stringify(args, null, 2), decodedString: text !== undefined };
}

// Code in a saved call can sit inside two JSON string literals. Attribute a
// complete formatted block only when its encoded field can be located exactly.
function locateToolCode(block, raw, base, layers) {
  if (block.decodedString && block.text) {
    let encoded = block.text;
    for (let i = 0; i < layers; i++) encoded = JSON.stringify(encoded).slice(1, -1);
    const at = raw.indexOf(encoded);
    if (at >= 0 && raw.indexOf(encoded, at + 1) < 0) {
      const start = base + Array.from(raw.slice(0, at)).length;
      block.sourceSpan = [start, start + Array.from(encoded).length];
    }
  }
  return block;
}

function traceMarkdownParts(text, start = 0) {
  const parts = [];
  let offset = start;
  function literal(text, kind = 'text', label = '') {
    if (text) parts.push({ kind, label, text, start: offset });
    offset += Array.from(text).length;
  }
  function inline(text) {
    let last = 0;
    for (const match of text.matchAll(/(?<!`)(`+)(?!`)([^`\n]+?)\1(?!`)/g)) {
      literal(text.slice(last, match.index));
      offset += match[1].length;
      literal(match[2], 'inline');
      offset += match[1].length;
      last = match.index + match[0].length;
    }
    literal(text.slice(last));
  }
  let last = 0;
  const fences = /^([ \t]{0,3}(`{3,}|~{3,})([^\r\n]*)\r?\n)([\s\S]*?)^[ \t]{0,3}\2[ \t]*\r?$/gm;
  for (const match of text.matchAll(fences)) {
    inline(text.slice(last, match.index));
    offset += Array.from(match[1]).length;
    literal(match[4], 'block', match[3].trim() || 'Code');
    offset += match[0].length - match[1].length - match[4].length;
    last = match.index + match[0].length;
  }
  inline(text.slice(last));
  return parts;
}

function traceCodeParts(message) {
  const source = message.content ?? '';
  const parts = [];
  let offset = 0;
  function literal(text, kind = 'text', label = '') {
    if (text) parts.push({ kind, label, text, start: offset });
    offset += Array.from(text).length;
  }
  function markdown(text) {
    for (const part of traceMarkdownParts(text, offset)) parts.push(part);
    offset += Array.from(text).length;
  }
  const marker = '\n[saved message fields]\n';
  const cut = source.lastIndexOf(marker);
  const main = cut < 0 ? source : source.slice(0, cut);
  const trailer = cut < 0 ? '' : source.slice(cut + marker.length);
  let fields = parseTraceJson(trailer);
  // The exporter sometimes clips just after the last complete call, before
  // the closing array and the run ID. Those calls can still be formatted.
  const clipped = !fields && /^\s*\{\s*"tool_calls"\s*:\s*\[/.test(trailer)
    && /\n… \[[\d,]+ characters omitted\]$/.exec(trailer);
  if (clipped) fields = parseTraceJson(trailer.slice(0, clipped.index) + ']}');
  const isRecord = fields && typeof fields === 'object' && !Array.isArray(fields);
  const bookkeeping = ['name', 'agent_run_id', 'tool_call_id'];
  const callKeys = ['tool_calls', 'function_call'];
  const hasTrailer = isRecord && [...bookkeeping, ...callKeys].some(key => Object.hasOwn(fields, key));
  const saved = message.role === 'assistant' && Array.isArray(fields?.tool_calls)
    ? fields.tool_calls.map(call => call?.function) : [];
  if (message.role === 'assistant' && fields?.function_call) saved.push(fields.function_call);
  const calls = saved.map(fn => toolCode(fn?.name, parseTraceJson(fn?.arguments)));
  const hasSaved = calls.length > 0 && calls.every(Boolean);
  // Uploaded traces may also carry content-bearing fields. Keep those visible
  // and strip bookkeeping only inside the exporter's explicit trailer.
  const extras = hasTrailer && Object.entries(fields).filter(([key]) =>
    !bookkeeping.includes(key) && !(hasSaved && callKeys.includes(key)));
  const extraParts = extras?.length ? [{ kind: 'block', label: 'Additional message fields',
    text: JSON.stringify(Object.fromEntries(extras), null, 2) }] : [];
  if (message.role === 'tool' || message.role === 'function') {
    const output = traceOutputParts(hasTrailer ? main : source);
    return output.concat(extraParts.map(part => ({ ...part, length: Array.from(part.text).length })));
  }
  let last = 0;
  const actions = [];
  if (message.role === 'assistant') {
    const pattern = /<action>\s*([^<>\n]+?)\s*<\/action>\s*<action_input>([\s\S]*?)<\/action_input>/g;
    for (const match of main.matchAll(pattern)) {
      const block = toolCode(match[1], parseTraceJson(match[2]));
      if (!block) continue;
      markdown(main.slice(last, match.index));
      parts.push(locateToolCode(block, match[0], offset, 1));
      offset += Array.from(match[0]).length;
      actions.push(block);
      last = match.index + match[0].length;
    }
  }
  const payload = !actions.length && /^\s*[\[{]/.test(main) ? parseTraceJson(main) : undefined;
  if (payload) {
    const pretty = JSON.stringify(payload, null, 2);
    if (pretty === main.trim()) {
      const leading = main.length - main.trimStart().length;
      literal(main.slice(0, leading));
      literal(pretty, 'block', 'JSON');
      literal(main.slice(leading + pretty.length));
    } else {
      parts.push({ kind: 'block', label: 'JSON', text: pretty });
      offset += Array.from(main).length;
    }
  } else if ((hasSaved || clipped) && !actions.length && (!main.trim() || main.trim() === 'null')) offset += Array.from(main).length;
  else markdown(main.slice(last));

  if (hasSaved) {
    calls.forEach((block, i) => {
      const mirror = actions.findIndex(a => a.label === block.label && a.text === block.text);
      if (mirror >= 0) actions.splice(mirror, 1);
      else parts.push(locateToolCode(block, source.slice(cut), offset, typeof saved[i].arguments === 'string' ? 2 : 1));
    });
    if (clipped) {
      offset += marker.length + Array.from(trailer.slice(0, clipped.index)).length;
      literal(clipped[0]);
    }
  } else if (clipped) {
    offset += marker.length;
    literal(trailer, 'block', 'Partial tool call');
  } else if (cut >= 0 && !hasTrailer) {
    literal(source.slice(cut));
  }
  parts.push(...extraParts);
  // Plain prose (or an empty body) also needs a formatted view when the
  // original carries bookkeeping. Source offsets still point into the record.
  if (!hasTrailer && !parts.some(part => part.kind !== 'text')) return null;
  return parts.map(part => ({ ...part, length: Array.from(part.text).length }));
}

function colorCode(text) {
  const fragment = document.createDocumentFragment();
  const lexemes = /("(?:\\[^\n]|[^"\\\n])*"|'(?:\\[^\n]|[^'\\\n])*')|(#[^\n]*)|\b(import|from|as|def|return|class|if|else|elif|for|in|while|with|try|except|raise|and|or|not|None|True|False|true|false|null|function|const|let|then|fi|do|done)\b|\b(\d+(?:\.\d+)?)\b/g;
  let last = 0;
  for (const match of text.matchAll(lexemes)) {
    fragment.append(text.slice(last, match.index));
    const type = match[1] ? 'string' : match[2] ? 'comment' : match[3] ? 'keyword' : 'number';
    fragment.append(readerElement('span', 'code-' + type, match[0]));
    last = match.index + match[0].length;
  }
  fragment.append(text.slice(last));
  return fragment;
}
