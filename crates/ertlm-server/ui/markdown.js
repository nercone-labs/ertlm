// Markdown to elements. Text of a model is never parsed as HTML: every element is made here,
// links only lead to web pages and mail addresses, and pictures are links, because loading
// them would tell their servers what is being read.

/** An element with properties and children (text or elements). */
export function h(tag, properties = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(properties)) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
    else if (name in element && name !== "list") element[name] = value;
    else element.setAttribute(name, value === true ? "" : value);
  }
  // (One by one: a call takes only so many arguments.)
  for (const child of children.flat()) if (child !== null && child !== undefined && child !== false) element.append(child);
  return element;
}

// (None of these tries two ways to read the same white space: a line can be all of it.)
const FENCE = /^( {0,3})(`{3,}|~{3,})([^`]*)$/;
const HEADING = /^ {0,3}(#{1,6})(?:\s(.*))?$/;
const RULE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(?:\s+([^\n]*)|)$/;
const QUOTE = /^ {0,3}> ?(.*)$/;

/** The line below the head of a table. */
const divides = (line) => line !== undefined && line.includes("-") && line.length < 5000
  && line.trim().replace(/^\||\|$/g, "").split("|").every((cell) => /^:?-+:?$/.test(cell.trim()));
/** A table begins at this line. */
const heads = (lines, at) => lines[at].includes("|") && divides(lines[at + 1]);
/** The width of a line's indentation, a tab being four columns. */
const indentation = (line) => /^\s*/.exec(line)[0].replace(/\t/g, "    ").length;
const DISPLAY = /^\s*(\$\$|\\\[)/;

/** The blocks of a text, each with the lines it is made of. */
function blocks(text) {
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const found = [];
  let i = 0;
  const until = (type, first, test, more = {}) => {
    let end = first;
    while (end < lines.length && test(lines[end], end)) end++;
    found.push({ type, lines: lines.slice(first, end), ...more });
    i = end;
  };
  let solid = 0;
  /** The first line from `at` on that is not empty. Asked for lines in their order, it looks at each once. */
  const nextSolid = (at) => {
    solid = Math.max(solid, at);
    while (solid < lines.length && !lines[solid].trim()) solid++;
    return solid;
  };
  while (i < lines.length) {
    const line = lines[i];
    const fence = FENCE.exec(line);
    if (!line.trim()) {
      i++;
    } else if (fence) {
      const [, indent, mark, info] = fence;
      let end = i + 1;
      const closes = (l) => l.trim().length >= mark.length && l.trim() === mark[0].repeat(l.trim().length);
      while (end < lines.length && !closes(lines[end])) end++;
      const body = lines.slice(i + 1, end).map((l) => (l.startsWith(indent) ? l.slice(indent.length) : l.trimStart()));
      found.push({ type: "code", lines: body, language: info.trim().split(/\s+/)[0], open: end >= lines.length });
      i = end + 1;
    } else if (DISPLAY.test(line)) {
      const close = DISPLAY.exec(line)[1] === "$$" ? "$$" : "\\]";
      const from = line.indexOf(DISPLAY.exec(line)[1]) + 2;
      let end = i;
      let at = line.indexOf(close, from);
      while (at < 0 && ++end < lines.length) at = lines[end].indexOf(close);
      const body = lines.slice(i, end + 1);
      // What follows the formula on its line is text, of its own block.
      const rest = at < 0 ? "" : lines[end].slice(at + 2);
      if (at >= 0) body[body.length - 1] = body.at(-1).slice(0, at);
      body[0] = body[0].slice(from);
      found.push({ type: "math", lines: body });
      if (rest.trim()) found.push({ type: "paragraph", lines: [rest] });
      i = end + 1;
    } else if (HEADING.test(line)) {
      const [, marks, title] = HEADING.exec(line);
      found.push({ type: "heading", level: marks.length, lines: [(title ?? "").trim().replace(/(^|\s)#+$/, "")] });
      i++;
    } else if (RULE.test(line)) {
      found.push({ type: "rule", lines: [line] });
      i++;
    } else if (QUOTE.test(line)) {
      until("quote", i, (l) => QUOTE.test(l) || (l.trim() && !ITEM.test(l) && !FENCE.test(l)));
    } else if (ITEM.test(line)) {
      // An item goes on while lines are indented, also after an empty one. Numbers after bullets
      // are another list.
      const [, base, mark] = ITEM.exec(line);
      const other = (l) => {
        const item = ITEM.exec(l);
        return item && indentation(l) <= indentation(base) + 1 && /\d/.test(item[2]) !== /\d/.test(mark);
      };
      // Code in an item is a part of it, with its empty lines and whatever looks like Markdown.
      let fenced = null;
      const inCode = (l) => {
        const fence = FENCE.exec(l.trimStart().replace(/^(?:[-*+]|\d{1,9}[.)])\s+/, ""));
        if (fenced) {
          if (fence && fence[2].startsWith(fenced) && !fence[3].trim()) fenced = null;
          return true;
        }
        fenced = fence?.[2] ?? null;
        return false;
      };
      const after = (from) => {
        const at = nextSolid(from);
        return at < lines.length && (/^\s{2,}\S|^\t/.test(lines[at]) || (ITEM.test(lines[at]) && !other(lines[at])));
      };
      until("list", i, (l, at) => inCode(l) || at === i || !other(l) && (ITEM.test(l) || /^\s{2,}\S|^\t/.test(l) || (!l.trim() && after(at))
        || (l.trim() && lines[at - 1]?.trim() && !HEADING.test(l) && !FENCE.test(l) && !RULE.test(l))));
    } else if (heads(lines, i)) {
      until("table", i, (l, at) => at < i + 2 || (l.includes("|") && l.trim()));
    } else {
      until("paragraph", i, (l, at) => at === i || (l.trim() && !FENCE.test(l) && !HEADING.test(l) && !RULE.test(l)
        && !QUOTE.test(l) && !DISPLAY.test(l) && !heads(lines, at) && !/^ {0,3}(?:[-*+]|1[.)])\s+\S/.test(l)));
    }
  }
  return found;
}

const link = (address, children) => /^(https?:\/\/|mailto:)/i.test(address)
  ? h("a", { href: address, target: "_blank", rel: "noopener noreferrer" }, children) : children;

const ADDRESS = /^\(\s*<?([^\s()<>]{1,2000}(?:\([^\s()]{0,200}\)[^\s()<>]{0,2000})?)>?(?:\s+"[^"\n]{0,500}")?\s*\)/;

/** Elements of a line of text. A link holds no other. */
function inline(text, depth = 0, links = true) {
  const out = [];
  let plain = "";
  const flush = () => { if (plain) out.push(plain); plain = ""; };
  const push = (node) => { flush(); out.push(...[node].flat()); };
  // What was found, or was not, is not looked for again until it is passed.
  const known = new Map();
  const find = (mark, from) => {
    const last = known.get(mark);
    if (last && from >= last.from && (last.at < 0 || from <= last.at)) return last.at;
    const at = text.indexOf(mark, from);
    known.set(mark, { from, at });
    return at;
  };
  // Where the first run of an odd number of `mark` ends: a single mark is not one of two.
  const findSingle = (mark, from) => {
    const last = known.get(`single ${mark}`);
    if (last && from >= last.from && (last.at < 0 || from <= last.at)) return last.at;
    let at = text.indexOf(mark, from);
    while (at >= 0 && text[at + 1] === mark) at = text.indexOf(mark, at + 2);
    known.set(`single ${mark}`, { from, at });
    return at;
  };
  // The address behind the last `](` that was looked at: many brackets may be open before it.
  let address = { at: -1, found: null };
  const addressAt = (at) => {
    if (address.at !== at) address = { at, found: ADDRESS.exec(text.slice(at, at + 5000)) };
    return address.found;
  };
  const inner = (part, linked = links) => (depth < 8 ? inline(part, depth + 1, linked) : [part]);
  let i = 0;
  while (i < text.length) {
    const c = text[i];
    if (c === "\\" && /[\\`*_{}[\]()#+\-.!|~<>$"']/.test(text[i + 1] ?? "") && !/[[(]/.test(text[i + 1])) {
      plain += text[i + 1];
      i += 2;
      continue;
    }
    if (c === "`") {
      let run = 1;
      while (text[i + run] === "`") run++;
      const mark = "`".repeat(run);
      const end = find(mark, i + run);
      if (end > 0) {
        const code = text.slice(i + run, end);
        push(h("code", {}, code.startsWith(" ") && code.endsWith(" ") && code.trim() ? code.slice(1, -1) : code));
        i = end + run;
      } else {
        plain += mark;
        i += run;
      }
      continue;
    }
    if (c === "\n") {
      push(h("br"));
      i++;
      continue;
    }
    if (c === "*" || c === "_" || c === "~") {
      const double = text[i + 1] === c;
      const triple = double && c !== "~" && text[i + 2] === c && /[^\s*_]/.test(text[i + 3] ?? "");
      const mark = triple ? c + c + c : double ? c + c : c;
      const opens = /\S/.test(text[i + mark.length] ?? "") && !(c === "_" && /\w/.test(text[i - 1] ?? ""));
      const search = double ? find : findSingle;
      const end = opens && (c !== "~" || double) ? search(mark, i + mark.length + 1) : -1;
      if (end > 0 && /\S/.test(text[end - 1]) && !(c === "_" && /\w/.test(text[end + mark.length] ?? ""))) {
        const part = inner(text.slice(i + mark.length, end));
        push(triple ? h("strong", {}, h("em", {}, part)) : h(c === "~" ? "del" : double ? "strong" : "em", {}, part));
        i = end + mark.length;
      } else {
        plain += mark;
        i += mark.length;
      }
      continue;
    }
    if (c === "[" || (c === "!" && text[i + 1] === "[")) {
      const start = i + (c === "!" ? 2 : 1);
      const end = find("]", start);
      const line = find("\n", start);
      const near = end >= 0 && end - start <= 1000 && (line < 0 || line > end) && text[end + 1] === "(";
      const found = near ? addressAt(end + 1) : null;
      if (found) {
        const name = text.slice(start, end);
        const shown = c === "!" ? [name || found[1]] : inner(name, false);
        push(links ? link(found[1], shown) : shown);
        i = end + 1 + found[0].length;
        continue;
      }
    }
    if (c === "<" && /^<br\s*\/?>/i.test(text.slice(i, i + 8))) {
      push(h("br"));
      i = text.indexOf(">", i) + 1;
      continue;
    }
    if (links && c === "h" && !/\w/.test(text[i - 1] ?? "")) {
      // (Written addresses are of ASCII: what follows without a space in Japanese is text.)
      const found = /^https?:\/\/[!#-;=?-_a-z|~]{1,2000}/.exec(text.slice(i, i + 2010));
      if (found) {
        const address = found[0].replace(/[.,;:!?)\]*_]+$/, "");
        push(link(address, [address]));
        i += address.length;
        continue;
      }
    }
    if ((c === "\\" && text[i + 1] === "(") || (c === "$" && /[^\s$\d]/.test(text[i + 1] ?? ""))) {
      const [open, close] = c === "$" ? ["$", "$"] : ["\\(", "\\)"];
      const end = find(close, i + open.length);
      // (Two dollars of one line are not always a formula: "$HOME:$PATH".)
      const closed = end > 0 && end - i < 1000 && !text.slice(i, end).includes("\n") && /\S/.test(text[end - 1])
        && (c !== "$" || !/\w/.test(text[end + 1] ?? ""));
      if (closed) {
        push(h("span", { className: "math" }, text.slice(i + open.length, end)));
        i = end + close.length;
        continue;
      }
    }
    plain += c;
    i++;
  }
  flush();
  return out;
}

const KEYWORDS = new Set(("abstract and as assert async await begin bool break case catch char class const continue def default "
  + "del delete do double elif else end enum export extends extern false final finally float fn for from func function global goto "
  + "if impl implements import in instanceof int interface is lambda let long loop match mod module mut namespace new nil None "
  + "nonlocal not null or package pass private protected pub public raise ref return select self Self short signed sizeof static "
  + "str string struct super switch template then this throw trait True true False try type typedef typeof undefined union unsafe "
  + "unsigned use using var void where while with yield SELECT FROM WHERE INSERT UPDATE DELETE JOIN GROUP ORDER BY LIMIT").split(" "));
const HASH = /^(py|python|sh|bash|zsh|shell|console|rb|ruby|yaml|yml|toml|make|makefile|dockerfile|r|perl|ini|conf)$/i;
const DASH = /^(sql|lua|haskell|hs|ada)$/i;
const PLAIN = /^(|text|txt|plain|plaintext|markdown|md|diff|log|output)$/i;

/** The code with its strings, comments, numbers and words told apart. */
function highlight(code, language) {
  if (PLAIN.test(language) || code.length > 200_000) return [code];
  const markup = /^(html|xml|svg|vue|jsx|tsx)$/i.test(language);
  const comment = markup ? "<!--[\\s\\S]*?(?:-->|$)|//[^\\n]*" : HASH.test(language) ? "#[^\\n]*"
    : DASH.test(language) ? "--[^\\n]*" : "//[^\\n]*|/\\*[\\s\\S]*?(?:\\*/|$)";
  const tokens = new RegExp(
    `(${comment})|("(?:[^"\\\\\\n]|\\\\.)*"?|'(?:[^'\\\\\\n]|\\\\.)*'|\`(?:[^\`\\\\]|\\\\[\\s\\S])*\`?)`
    + `|(\\b(?:0x[\\da-fA-F_]+|\\d[\\d_]*(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)\\b)`
    + (markup ? "|(</?[a-zA-Z][\\w.-]*)" : "|([A-Za-z_][\\w]*)") + "(?=(\\s*\\()?)", "g");
  const out = [];
  let last = 0;
  for (const found of code.matchAll(tokens)) {
    const [all, remark, text, number, word, call] = found;
    const kind = remark ? "comment" : text ? "string" : number ? "number"
      : markup || KEYWORDS.has(word) ? "keyword" : call ? "call" : null;
    if (!kind || !all) continue;
    out.push(code.slice(last, found.index), h("span", { className: `code-${kind}` }, all));
    last = found.index + all.length;
  }
  out.push(code.slice(last));
  return out;
}

/** Quotes and lists inside of each other beyond this are shown as they are written. */
const DEEPEST = 12;

function list(lines, hooks, depth) {
  const first = ITEM.exec(lines[0]);
  const ordered = /\d/.test(first[2]);
  const base = indentation(first[1]);
  const items = [];
  let fenced = null;
  for (const line of lines) {
    const item = ITEM.exec(line);
    // (What looks like an item in code is code.)
    const fence = FENCE.exec((item ? item[3] ?? "" : line).trimStart());
    if (item && !fenced && indentation(item[1]) <= base + 1) items.push([item[3] ?? ""]);
    else items.at(-1).push(line.replace(/^\t+/, (tabs) => "    ".repeat(tabs.length)));
    if (fence) fenced = fenced ? (fence[2].startsWith(fenced) && !fence[3].trim() ? null : fenced) : fence[2];
  }
  return h(ordered ? "ol" : "ul", { start: ordered ? parseInt(first[2], 10) : undefined }, items.map((item) => {
    const task = /^\[([ xX])\]\s+/.exec(item[0]);
    if (task) item[0] = item[0].slice(task[0].length);
    const indent = item.slice(1).reduce((least, l) => (l.trim() ? Math.min(least, /^\s*/.exec(l)[0].length) : least), 8);
    const body = [item[0], ...item.slice(1).map((l) => l.slice(Math.min(indent, /^\s*/.exec(l)[0].length)))].join("\n");
    const parts = blocks(body).map((block) => element(block, hooks, depth + 1));
    // A paragraph alone in its item needs no space around it.
    const children = parts.flatMap((part, i) => (part.tagName === "P" && i === 0 ? [...part.childNodes] : [part]));
    return h("li", { className: task ? "task" : "" },
      task && h("input", { type: "checkbox", checked: task[1] !== " ", disabled: true }), children);
  }));
}

function table(lines) {
  const cells = (line) => {
    const inner = line.trim().replace(/^\|/, "").replace(/(^|[^\\])\|$/, "$1");
    return inner.split(/(?<!\\)\|/).map((cell) => cell.trim().replace(/\\\|/g, "|"));
  };
  const align = cells(lines[1]).map((c) => (c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : "left"));
  const head = cells(lines[0]);
  // (Cells that a line leaves out are one: thousands of columns may stand above short lines.)
  const row = (tag, line) => h("tr", {}, line.slice(0, head.length).map((cell, i) =>
    h(tag, { className: `align-${align[i] ?? "left"}` }, inline(cell))), line.length < head.length && h(tag, { colSpan: head.length - line.length }));
  return h("div", { className: "table" }, h("table", {},
    h("thead", {}, row("th", head)), h("tbody", {}, lines.slice(2).map((line) => row("td", cells(line))))));
}

/** Coloured once it is whole: while it is written it is made anew many times. */
const codeOf = (text, block) => h("code", {}, block.open ? [text] : highlight(text, block.language));

function element(block, hooks, depth = 0) {
  const text = block.lines.join("\n");
  if (depth > DEEPEST) return h("p", {}, text);
  switch (block.type) {
    case "code": return h("figure", { className: "code" },
      h("figcaption", {}, h("span", {}, block.language || "text"), hooks.codeActions(text, block.language, block.open)),
      h("pre", { tabIndex: 0 }, codeOf(text, block)));
    case "math": return h("div", { className: "math block" }, text.trim());
    case "heading": return h(`h${block.level}`, {}, inline(text));
    case "rule": return h("hr");
    case "quote": return h("blockquote", {}, blocks(block.lines.map((l) => QUOTE.exec(l)?.[1] ?? l).join("\n"))
      .map((inner) => element(inner, hooks, depth + 1)));
    case "list": return list(block.lines, hooks, depth);
    case "table": return table(block.lines);
    default: return h("p", {}, inline(block.lines.map((l) => l.trim()).join("\n")));
  }
}

/**
 * Shows Markdown in an element. Called again with more text it only makes the blocks anew
 * that changed, so that a long answer costs little while it grows.
 */
export class MarkdownView {
  constructor(target, hooks) {
    this.target = target;
    this.hooks = hooks;
    this.shown = [];
  }

  update(text) {
    const next = blocks(text);
    let same = 0;
    const keys = next.map((block) => JSON.stringify(block));
    while (same < keys.length && same < this.shown.length && this.shown[same] === keys[same]) same++;
    while (this.target.childNodes.length > same) this.target.lastChild.remove();
    for (const block of next.slice(same)) this.target.append(element(block, this.hooks));
    this.shown = keys;
  }
}
