import { MarkdownView, h } from "./markdown.js";

// ---------------------------------------------------------------- pictures

const PATHS = {
  logo: "M8.2 3h13.3l-1.3 4.2H6.9zM6.2 9.9h11.6l-1.3 4.2H4.9zM4.2 16.8h13.3L16.2 21H2.9z",
  edit: "M11 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-6M18.4 2.6a2 2 0 0 1 2.9 2.9L12 14.8 8 16l1.2-4z",
  search: "M10.5 18a7.5 7.5 0 1 0 0-15 7.5 7.5 0 0 0 0 15zM21 21l-5.2-5.2",
  cube: "M12 2.5 20.5 7v10L12 21.5 3.5 17V7zM3.5 7 12 11.8 20.5 7M12 11.8v9.7",
  gear: "M12 15.2a3.2 3.2 0 1 0 0-6.4 3.2 3.2 0 0 0 0 6.4zM10 2.8h4l.6 2.7 1.9 1.1 2.6-.8 2 3.4-2 1.9v2.2l2 1.9-2 3.4-2.6-.8-1.9 1.1-.6 2.7h-4l-.6-2.7-1.9-1.1-2.6.8-2-3.4 2-1.9v-2.2l-2-1.9 2-3.4 2.6.8 1.9-1.1z",
  plus: "M12 5v14M5 12h14", up: "M12 19V5M5.5 11.5 12 5l6.5 6.5", close: "M6 6l12 12M18 6 6 18",
  copy: "M9 9h11v11H9zM5 15H4V4h11v1", check: "M5 12.5 10 17.5 19.5 7",
  redo: "M20 11a8 8 0 0 0-14.3-4L3.5 9M3.5 4v5h5M4 13a8 8 0 0 0 14.3 4l2.2-2M20.5 20v-5h-5",
  fork: "M6 3v12M18 9a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM6 21a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM18 9a9 9 0 0 1-9 9",
  trash: "M3.5 6h17M8 6V3.5h8V6M5.5 6l1 14.5h11l1-14.5M10 10.5v6M14 10.5v6",
  bulb: "M9 18h6M10 21.5h4M15.5 14.5c.3-1.2 1-2 1.7-2.8A6.5 6.5 0 1 0 6.8 11.7c.7.8 1.4 1.6 1.7 2.8z",
  file: "M14 2.5H6A1.5 1.5 0 0 0 4.5 4v16A1.5 1.5 0 0 0 6 21.5h12a1.5 1.5 0 0 0 1.5-1.5V8zM14 2.5V8h5.5M8.5 13h7M8.5 17h7",
  chat: "M21 14.5a2 2 0 0 1-2 2H8l-4.5 4V5.5a2 2 0 0 1 2-2H19a2 2 0 0 1 2 2z",
  chevron: "M6 9l6 6 6-6", left: "M15 6l-6 6 6 6", right: "M9 6l6 6-6 6",
  eye: "M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12zM12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z",
  tokens: "M4 17h4M4 12h9M4 7h16", clock: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 7v5l3.5 2",
  speed: "M12 14l4-4M4.2 18a9.5 9.5 0 1 1 15.6 0", bolt: "M13 2.5 4 14h7l-1 7.5L19 10h-7z",
  stop: "M7 7h10v10H7z",
};

function icon(name) {
  const make = (tag, attributes) => {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    return element;
  };
  const picture = make("svg", { viewBox: "0 0 24 24", class: `icon icon-${name}`, "aria-hidden": "true" });
  picture.append(make("path", { d: PATHS[name] }));
  return picture;
}

const button = (name, label, onclick, properties = {}, ...more) =>
  h("button", { type: "button", title: label, "aria-label": label, className: "tool", onclick, ...properties }, icon(name), ...more);

// ------------------------------------------------------------- what is kept

/** Conversations, in this browser only. */
const store = {
  database: null,
  memory: new Map(),
  async open() {
    try {
      this.database = await new Promise((resolve, reject) => {
        const request = indexedDB.open("ertlm", 1);
        request.onupgradeneeded = () => request.result.createObjectStore("chats", { keyPath: "id" });
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
    } catch {
      toast("This browser keeps nothing here: chats are gone when the page closes.", true);
    }
  },
  run(mode, act) {
    return new Promise((resolve, reject) => {
      const transaction = this.database.transaction("chats", mode);
      const request = act(transaction.objectStore("chats"));
      transaction.oncomplete = () => resolve(request.result);
      transaction.onabort = transaction.onerror = () => reject(transaction.error);
    });
  },
  async all() {
    return this.database ? this.run("readonly", (chats) => chats.getAll()) : [];
  },
  /** Chats that were kept once: one that is gone since was deleted in another page. */
  known: new Set(),
  /** Tells other pages of this browser which chat changed. */
  channel: "BroadcastChannel" in window ? new BroadcastChannel("ertlm") : null,
  /** Keep a chat, together with what other pages added to it. */
  async put(chat) {
    if (!this.database || chats.get(chat.id) !== chat) return;
    try {
      await new Promise((resolve, reject) => {
        const transaction = this.database.transaction("chats", "readwrite");
        const kept = transaction.objectStore("chats");
        const request = kept.get(chat.id);
        request.onsuccess = () => {
          if (!request.result && this.known.has(chat.id)) return;
          if (request.result) merge(chat, request.result);
          kept.put(chat);
          this.known.add(chat.id);
        };
        transaction.oncomplete = resolve;
        transaction.onabort = transaction.onerror = () => reject(transaction.error);
      });
      this.channel?.postMessage(chat.id);
    } catch (error) {
      toast(`The chat could not be kept: ${error?.message ?? error}`, true);
    }
  },
  async remove(id) {
    try {
      if (this.database) await this.run("readwrite", (kept) => kept.delete(id));
      this.channel?.postMessage(id);
    } catch (error) {
      toast(`The chat could not be deleted: ${error?.message ?? error}`, true);
    }
  },
  /** Another page changed a chat. */
  async changed(id) {
    if (!this.database) return;
    const kept = await this.run("readonly", (all) => all.get(id));
    if (kept) {
      this.known.add(id);
      const mine = chats.get(id);
      if (mine) merge(mine, kept);
      else chats.set(id, kept);
    } else if (chats.delete(id)) {
      running.get(id)?.control.abort();
      tabs = tabs.filter((tab) => tab !== id);
      if (current === id) return show(null);
    }
    render();
  },
};

/** How new a message is, or the title and system message of a chat. (Those of earlier versions do not say.) */
const revisionOf = (kept) => kept.revision ?? 0;

/** What was changed is newer than every copy of it: also than one that another page changed before. */
function revise(changed) {
  changed.revision = Math.max(Date.now(), revisionOf(changed) + 1);
}

/** Take into `chat` what another page added to it or changed later, and drop the messages deleted there. */
function merge(chat, other) {
  const mine = chat.messages;
  const newer = Object.entries(other.messages).filter(([id, theirs]) => !Object.hasOwn(mine, id) || revisionOf(theirs) > revisionOf(mine[id]));
  chat.messages = { ...mine, ...Object.fromEntries(newer) };
  if (revisionOf(other) > revisionOf(chat)) Object.assign(chat, { title: other.title, system: other.system, revision: other.revision });
  chat.updated = Math.max(chat.updated, other.updated);
  for (const id of new Set([...(chat.removed ?? []), ...(other.removed ?? [])])) dropMessage(chat, id);
  if (chat.leaf && !chat.messages[chat.leaf]) chat.leaf = other.leaf && chat.messages[other.leaf] ? other.leaf : null;
}
store.channel?.addEventListener("message", ({ data }) => { store.changed(data).catch(() => {}); });

const SETTINGS = "ertlm.settings";
const settings = {
  theme: "system", key: "", showStatistics: true, showReasoning: false, enterSends: true, system: "",
  sampler: {}, maxTokens: "", thinking: null, effort: null, wide: false,
};

function readSettings() {
  try {
    Object.assign(settings, JSON.parse(localStorage.getItem(SETTINGS)) ?? {});
  } catch { /* Nothing was kept, or nothing that can be read. */ }
}
// (Of another page: else this one would write its old ones back.)
addEventListener("storage", (event) => {
  if (event.key !== SETTINGS) return;
  readSettings();
  applySettings();
  updateComposer();
});

function keepSettings() {
  try {
    localStorage.setItem(SETTINGS, JSON.stringify(settings));
  } catch { /* A browser that keeps nothing still works until it is closed. */ }
  applySettings();
}

function applySettings() {
  const root = document.documentElement;
  if (settings.theme === "system") delete root.dataset.theme;
  else root.dataset.theme = settings.theme;
  root.classList.toggle("no-statistics", !settings.showStatistics);
}

// --------------------------------------------------------------- the server

class APIFailure extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function ask(path, body, signal) {
  const headers = { "content-type": "application/json" };
  if (settings.key) headers.authorization = `Bearer ${settings.key}`;
  let response;
  try {
    response = await fetch(path, body ? { method: "POST", headers, body: JSON.stringify(body), signal } : { headers, signal });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new APIFailure(0, "The server cannot be reached.");
  }
  if (response.ok) return response;
  const answer = await response.json().catch(() => null);
  throw new APIFailure(response.status, answer?.error?.message ?? `The server answered ${response.status}.`);
}

/** The events of a stream, as they come. */
async function* eventsOf(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let held = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    held += value;
    const frames = held.split("\n\n");
    held = frames.pop();
    for (const frame of frames) {
      let name = "message";
      const data = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith("event: ")) name = line.slice(7);
        else if (line.startsWith("data: ")) data.push(line.slice(6));
      }
      if (data.length) yield { name, data: JSON.parse(data.join("\n")) };
    }
  }
}

// ------------------------------------------------------------------- state

let model = null;
const chats = new Map();
/** Chats with a tab, and the one that is seen (`null`: a new one). */
let tabs = [];
let current = null;
/** Answers being made: for each chat, what stops it and what is known of it. */
const running = new Map();
/** Files for the next message, and its system message in a new chat. */
let files = [];
let draftSystem = null;
/** The message that is being changed, and its text so far. */
let editing = null;
/** Messages whose reasoning somebody opened or closed. */
const unfolded = new Map();

const newId = () => (crypto.randomUUID ? crypto.randomUUID()
  : [...crypto.getRandomValues(new Uint8Array(16))].map((byte) => byte.toString(16).padStart(2, "0")).join(""));

/** The messages from the first to the last one that is seen. */
function pathOf(chat) {
  const path = [];
  for (let id = chat.leaf; id; id = chat.messages[id]?.parent) {
    if (!chat.messages[id]) break;
    path.unshift(chat.messages[id]);
  }
  return path;
}

const siblings = (chat, message) => Object.values(chat.messages)
  .filter((other) => other.parent === message.parent).sort((a, b) => a.created - b.created);

/** The end of the newest branch below a message. */
function leafBelow(chat, id) {
  for (;;) {
    const next = Object.values(chat.messages).filter((m) => m.parent === id).sort((a, b) => b.created - a.created)[0];
    if (!next) return id;
    id = next.id;
  }
}

function addMessage(chat, parent, message) {
  const added = { id: newId(), parent, created: Date.now(), ...message };
  revise(added);
  // (Two of one moment keep their order.)
  while (Object.values(chat.messages).some((m) => m.parent === parent && m.created >= added.created)) added.created++;
  chat.messages[added.id] = added;
  chat.leaf = added.id;
  chat.updated = Date.now();
  return added;
}

/** Drop a message and all that follow it. It is remembered as deleted: another page may still have it. */
function dropMessage(chat, id) {
  Object.values(chat.messages).filter((m) => m.parent === id).forEach((m) => dropMessage(chat, m.id));
  delete chat.messages[id];
  chat.removed ??= [];
  if (!chat.removed.includes(id)) chat.removed.push(id);
}

function removeMessage(chat, id) {
  // (Another page may have deleted it meanwhile.)
  if (!chat.messages[id]) return;
  const parent = chat.messages[id].parent;
  dropMessage(chat, id);
  const other = Object.values(chat.messages).filter((m) => m.parent === parent).sort((a, b) => b.created - a.created)[0];
  chat.leaf = other ? leafBelow(chat, other.id) : parent;
}

/** The text of a message as the model gets it: with its files. */
function wholeText(message) {
  const parts = (message.files ?? []).map((file) => {
    const longest = Math.max(2, ...[...file.text.matchAll(/`{3,}/g)].map((run) => run[0].length));
    const fence = "`".repeat(longest + 1);
    return `${file.name}\n${fence}\n${file.text}\n${fence}`;
  });
  return [...parts, message.text].filter(Boolean).join("\n\n");
}

// ----------------------------------------------------------------- answers

function requestOf(chat, path) {
  const messages = [];
  if (chat.system) messages.push({ role: "system", content: chat.system });
  for (const message of path) {
    if (message.role === "user") messages.push({ role: "user", content: wholeText(message) });
    // (An answer that failed before it began is none.)
    else if (message.text || message.reasoning) messages.push({ role: "assistant", content: message.text, reasoning: message.reasoning || undefined });
  }
  const request = { messages, stream: true };
  const sampler = Object.fromEntries(Object.entries(settings.sampler).filter(([, value]) => value !== "" && value !== null));
  if (Object.keys(sampler).length) request.sampler = sampler;
  if (settings.maxTokens) request.max_tokens = Number(settings.maxTokens);
  if (settings.thinking !== null) request.thinking = settings.thinking;
  if (settings.effort && settings.thinking !== false) request.reasoning_effort = settings.effort;
  return request;
}

async function answer(chat, parent) {
  if (running.has(chat.id)) return;
  chat.leaf = parent;
  const path = pathOf(chat);
  const message = addMessage(chat, parent, { role: "assistant", text: "", reasoning: "", model: model?.id ?? "" });
  const control = new AbortController();
  const live = { control, message, started: performance.now(), first: null, tokens: 0, prompt: null };
  running.set(chat.id, live);
  if (chat.id === current) following = true;
  render();
  // An answer that is long in the making is kept now and then, a chat that takes long to write less often.
  let keeper = null;
  let written = null;
  const keep = async () => {
    const began = performance.now();
    if (written !== message.revision) {
      written = message.revision;
      await store.put(chat);
    }
    if (running.get(chat.id) === live) keeper = setTimeout(keep, Math.min(60_000, Math.max(5000, 100 * (performance.now() - began))));
  };
  keep();
  try {
    let ended = false;
    for await (const { name, data } of eventsOf(await ask("/api/v1/chat", requestOf(chat, path), control.signal))) {
      if (name === "progress") {
        live.prompt = data;
      } else if (name === "reasoning" || name === "content") {
        live.first ??= performance.now();
        live.tokens = data.tokens;
        message[name === "content" ? "text" : "reasoning"] += data.text;
        revise(message);
      } else if (name === "done") {
        Object.assign(message, { finish: data.finish_reason, timings: data.timings, context: data.usage.prompt_tokens + data.usage.completion_tokens });
        const question = chat.messages[parent];
        if (question) {
          question.prompt = { ...data.timings, total: data.usage.prompt_tokens };
          revise(question);
        }
        ended = true;
      } else if (name === "error") {
        throw new APIFailure(0, data.error.message);
      }
      // (Another page deleted it: nobody will see the answer.)
      if (!chat.messages[message.id]) control.abort();
      refreshLive(chat, message);
    }
    if (!ended) throw new APIFailure(0, "The connection ended before the answer did.");
  } catch (error) {
    if (error.name === "AbortError") {
      message.finish = "stopped";
      if (live.first) {
        const seconds = (performance.now() - live.first) / 1000;
        message.timings = { generated_tokens: live.tokens, generation_seconds: seconds, generation_tokens_per_second: seconds > 0 ? (live.tokens - 1) / seconds : null };
      }
    } else {
      message.finish = "error";
      message.error = error.message;
      if (error.status === 401) openSettings("The server asks for an API key.");
    }
  } finally {
    clearTimeout(keeper);
    running.delete(chat.id);
    revise(message);
    if (!message.text && !message.reasoning && message.finish === "stopped") removeMessage(chat, message.id);
    chat.updated = Date.now();
    await store.put(chat);
    if (chat.id === current) render();
    else renderAround();
  }
}

function send() {
  const text = input.value.trim();
  if ((!text && !files.length) || !model?.chat || (current && running.has(current))) return;
  let chat = chats.get(current);
  if (!chat) {
    const title = (text || files[0].name).replace(/\s+/g, " ").slice(0, 80);
    chat = { id: newId(), title, created: Date.now(), updated: Date.now(), system: draftSystem ?? settings.system, messages: {}, leaf: null };
    chats.set(chat.id, chat);
    tabs.push(chat.id);
    draftSystem = null;
    show(chat.id);
  }
  const question = addMessage(chat, chat.leaf, { role: "user", text, files });
  files = [];
  editing = null;
  input.value = "";
  resizeInput();
  answer(chat, question.id);
}

// ------------------------------------------------------------- the messages

const number = (value, digits = 0) => value.toLocaleString("en", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const duration = (seconds) => (seconds < 1 ? `${Math.round(seconds * 1000)}ms` : seconds < 60 ? `${number(seconds, 1)}s` : `${Math.floor(seconds / 60)}min ${Math.round(seconds % 60)}s`);
const figure = (name, title, text) => h("span", { title }, icon(name), text);

function copyButton(text, label = "Copy") {
  const copy = button("copy", label, async () => {
    try {
      if (navigator.clipboard) await navigator.clipboard.writeText(text());
      else copyOldWay(text());
      copy.replaceChildren(icon("check"));
      setTimeout(() => copy.replaceChildren(icon("copy")), 1200);
    } catch {
      toast("The browser did not allow copying.", true);
    }
  });
  return copy;
}

/** Browsers give the clipboard only to pages over TLS or of this very machine. */
function copyOldWay(text) {
  const area = h("textarea", { value: text, className: "aside" });
  (document.querySelector("dialog[open]") ?? document.body).append(area);
  area.select();
  const done = document.execCommand("copy");
  area.remove();
  if (!done) throw new Error();
}

const hooks = {
  codeActions: (code, language, open) => !open && [
    /^(html|svg)$/i.test(language ?? "") && button("eye", "Preview", () => preview(code)),
    copyButton(() => code, "Copy the code"),
  ],
};

/** A page the model wrote, in a frame that reaches nothing. */
function preview(code) {
  const frame = h("iframe", { src: "/ui/preview.html", title: "Preview", sandbox: "allow-scripts" });
  const ready = (event) => {
    if (event.source === frame.contentWindow && event.data === "ready") frame.contentWindow.postMessage(code, "*");
  };
  addEventListener("message", ready);
  dialog("Preview", "preview", [frame], () => removeEventListener("message", ready));
}

function statistics(message, live) {
  const seconds = live?.first ? (performance.now() - live.first) / 1000 : 0;
  const timings = live
    ? { generated_tokens: live.tokens, generation_seconds: seconds, generation_tokens_per_second: seconds > 0.3 ? (live.tokens - 1) / seconds : null }
    : message.timings;
  const parts = [message.model && h("span", { className: "chip" }, icon("cube"), h("span", { className: "name" }, message.model))];
  if (timings?.generated_tokens) {
    parts.push(figure("tokens", "Tokens generated", `${number(timings.generated_tokens)} tokens`));
    parts.push(figure("clock", "Time to generate them", duration(timings.generation_seconds)));
    if (timings.generation_tokens_per_second) parts.push(figure("speed", "Speed of generation", `${number(timings.generation_tokens_per_second, 2)} t/s`));
    if (timings.draft_acceptance_rate != null) parts.push(figure("bolt", "Guessed tokens that were right", `${number(timings.draft_acceptance_rate * 100)}%`));
  }
  return h("div", { className: "statistics" }, parts);
}

function promptStatistics(message) {
  const p = message.prompt;
  if (!p) return null;
  return h("div", { className: "statistics" },
    figure("tokens", "Tokens of the whole prompt", `${number(p.total)} tokens`),
    figure("clock", "Time to read it", duration(p.prompt_seconds)),
    p.prompt_tokens_per_second && figure("speed", "Speed of reading what was new", `${number(p.prompt_tokens_per_second, 2)} tokens/s`),
    p.cache_hit_rate > 0 && figure("bolt", `${number(p.cached_tokens)} tokens were still known from before`, `${number(p.cache_hit_rate * 100)}% cached`));
}

function branches(chat, message) {
  const all = siblings(chat, message);
  if (all.length < 2) return null;
  const at = all.indexOf(message);
  const go = (step) => () => {
    chat.leaf = leafBelow(chat, all[at + step].id);
    store.put(chat);
    render();
  };
  return h("span", { className: "branches" },
    button("left", "Earlier version", go(-1), { disabled: at === 0 }), `${at + 1}/${all.length}`,
    button("right", "Later version", go(1), { disabled: at === all.length - 1 }));
}

function fork(chat, message) {
  const copy = structuredClone(chat);
  Object.assign(copy, { id: newId(), title: `${chat.title} (fork)`.slice(0, 90), created: Date.now(), updated: Date.now(), leaf: message.id });
  const kept = new Set(pathOf(copy).map((m) => m.id));
  for (const id of Object.keys(copy.messages)) if (!kept.has(id)) delete copy.messages[id];
  chats.set(copy.id, copy);
  store.put(copy);
  tabs.push(copy.id);
  show(copy.id);
}

function editor(chat, message) {
  const area = h("textarea", {
    value: editing.text, rows: Math.min(16, editing.text.split("\n").length + 1), "aria-label": "Edit the message",
    oninput: () => { editing.text = area.value; },
  });
  const done = () => { editing = null; render(); };
  const save = () => {
    if (running.has(chat.id) || (!area.value.trim() && !message.files?.length)) return;
    editing = null;
    if (message.role === "user") {
      const changed = addMessage(chat, message.parent, { role: "user", text: area.value, files: message.files ?? [] });
      answer(chat, changed.id);
    } else {
      addMessage(chat, message.parent, { ...message, id: newId(), created: Date.now(), text: area.value });
      store.put(chat);
      render();
    }
  };
  area.addEventListener("keydown", (event) => {
    if (composing(event)) return;
    if (event.key === "Escape") done();
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) save();
  });
  queueMicrotask(() => area.focus());
  return h("div", { className: "editor" }, area, h("div", { className: "row" },
    h("button", { type: "button", className: "plain", onclick: done }, "Cancel"),
    h("button", { type: "button", className: "main", onclick: save }, message.role === "user" ? "Send" : "Save")));
}

/** The parts of an answer that change while it is made. */
function answerView(chat, message) {
  const reasoning = h("div", { className: "markdown" });
  const text = h("div", { className: "markdown" });
  const summary = h("span");
  const details = h("details", { className: "reasoning", open: unfolded.get(message.id) ?? settings.showReasoning },
    h("summary", { onclick: () => unfolded.set(message.id, !details.open) }, icon("bulb"), summary, icon("chevron")), reasoning);
  const status = h("div", { className: "status", role: "status" });
  const numbers = h("div");
  const views = [new MarkdownView(reasoning, hooks), new MarkdownView(text, hooks)];
  const update = () => {
    const live = running.get(chat.id)?.message === message ? running.get(chat.id) : null;
    details.hidden = !message.reasoning;
    summary.textContent = live && !message.text ? "Reasoning…" : "Reasoning";
    views[0].update(message.reasoning ?? "");
    views[1].update(message.text);
    status.hidden = !live || live.first !== null;
    if (live && !live.first) {
      const { prompt_tokens: all, cached_tokens: cached, processed_tokens: processed } = live.prompt ?? {};
      status.textContent = all > cached ? `Processing ${Math.floor(((processed - cached) / (all - cached)) * 100)}%` : "Processing…";
    }
    // (Of code that is still being written the end is what is new.)
    const code = live && text.lastElementChild?.matches(".code") && text.lastElementChild.querySelector("pre");
    if (code) code.scrollTop = code.scrollHeight;
    numbers.replaceChildren(statistics(message, live));
  };
  update();
  return { nodes: [details, status, text, numbers], update };
}

let seen = null;

function messageView(chat, message, busy) {
  if (editing?.id === message.id) return h("article", { className: `message ${message.role}` }, editor(chat, message));
  const change = (act) => () => { act(); store.put(chat); render(); };
  const tools = h("div", { className: "tools" },
    copyButton(() => message.text),
    button("edit", "Edit", () => { editing = { id: message.id, text: message.text }; render(); }, { disabled: busy }),
    message.role === "assistant" && button("redo", "Answer again", () => answer(chat, message.parent), { disabled: busy }),
    button("fork", "Continue in a new chat from here", () => fork(chat, message), { disabled: busy }),
    button("trash", "Delete from here on", () => {
      const below = Object.values(chat.messages).some((other) => other.parent === message.id);
      if (!below || confirm("Delete this message and all that follow it? This cannot be undone.")) change(() => removeMessage(chat, message.id))();
    }, { disabled: busy }),
    branches(chat, message));
  if (message.role === "user") {
    return h("article", { className: "message user", "aria-label": "You" },
      message.files?.length > 0 && h("div", { className: "files" }, message.files.map((file) => h("span", { className: "file" }, icon("file"), file.name))),
      message.text && h("div", { className: "bubble" }, message.text), promptStatistics(message), tools);
  }
  const view = answerView(chat, message);
  if (busy && running.get(chat.id).message === message) seen = { message, update: view.update };
  const notes = { length: "The answer reached the most tokens it may have.", error: message.error };
  return h("article", { className: "message assistant", "aria-label": "Answer" }, view.nodes.slice(0, 3),
    notes[message.finish] && h("p", { className: `note ${message.finish}` }, notes[message.finish]), view.nodes[3], !(busy && seen?.message === message) && tools);
}

// ---------------------------------------------------------------- the page

const messages = h("div", { className: "messages" });
const greeting = h("header", { className: "greeting" }, h("h1", {}, "Hello there"), h("p", {}, "Type a message or upload files to get started"));
const input = h("textarea", { placeholder: "Type a message…", rows: 1, "aria-label": "Message" });
const attached = h("div", { className: "files" });
const picker = h("input", { type: "file", multiple: true, hidden: true });
const ring = h("span", { className: "ring", role: "img" });
const chip = h("button", { type: "button", className: "chip", title: "About the model", onclick: () => openModel() });
const sendButton = h("button", { type: "button", className: "send" });
const bulb = button("bulb", "The model is asked to think first", () => openMenu(), { hidden: true, className: "tool lit" });
const plus = button("plus", "More", () => openMenu(), { className: "tool round", "aria-haspopup": "menu" });
const composer = h("form", { className: "composer" }, attached, input,
  h("div", { className: "row" }, plus, bulb, h("span", { className: "space" }), ring, chip, sendButton), picker);
const scroller = h("main", {}, h("div", { className: "column" }, greeting, messages));
const tabBar = h("nav", { className: "tabs", "aria-label": "Open chats" });
const sidebar = h("aside", { "aria-label": "Chats" });
const toasts = h("div", { className: "toasts", "aria-live": "polite" });
const rail = h("nav", { className: "rail", "aria-label": "ErtLM" },
  h("button", { type: "button", className: "tool logo", title: "Chats", "aria-label": "Chats", onclick: () => toggleSidebar() }, icon("logo")),
  button("edit", "New chat", () => show(null)), button("search", "Search chats", () => toggleSidebar(true, true)),
  button("cube", "Model", () => openModel()), button("gear", "Settings", () => openSettings()));

/** Whether the end of the chat stays in sight while it grows: until somebody scrolls up. */
let following = true;
let lastTop = 0;
const narrow = matchMedia("(max-width: 700px)");
scroller.addEventListener("scroll", () => {
  if (scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 40) following = true;
  else if (scroller.scrollTop < lastTop - 1) following = false;
  lastTop = scroller.scrollTop;
});

function resizeInput() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 260)}px`;
  updateComposer();
}

function updateComposer() {
  const busy = current && running.has(current);
  sendButton.replaceChildren(icon(busy ? "stop" : "up"));
  sendButton.title = busy ? "Stop" : "Send";
  sendButton.setAttribute("aria-label", sendButton.title);
  sendButton.classList.toggle("stop", Boolean(busy));
  sendButton.disabled = !busy && ((!input.value.trim() && !files.length) || !model?.chat);
  attached.replaceChildren(...files.map((file, at) => h("span", { className: "file" }, icon("file"), file.name,
    button("close", `Remove ${file.name}`, () => { files.splice(at, 1); updateComposer(); }))));
  bulb.hidden = settings.thinking !== true;
  chip.replaceChildren(icon("cube"), h("span", { className: "name" }, model?.id ?? "no model"));
  const chat = chats.get(current);
  const last = chat && pathOf(chat).findLast((message) => message.context);
  const used = last && model ? last.context / model.context_length : 0;
  ring.hidden = !used;
  ring.style.setProperty("--used", `${Math.min(used, 1) * 360}deg`);
  ring.title = used ? `${number(last.context)} of ${number(model.context_length)} tokens of context (${number(used * 100, 1)}%)` : "";
  ring.setAttribute("aria-label", ring.title);
}

function render() {
  const chat = chats.get(current);
  const path = chat ? pathOf(chat) : [];
  const busy = Boolean(chat && running.has(chat.id));
  seen = null;
  document.body.classList.toggle("empty", !path.length);
  document.title = chat ? chat.title : "ErtLM";
  const top = scroller.scrollTop;
  messages.replaceChildren(...(chat?.system ? [h("details", { className: "system" }, h("summary", {}, icon("chat"), "System message", icon("chevron")), h("p", {}, chat.system))] : []),
    ...path.map((message) => messageView(chat, message, busy)));
  scroller.scrollTop = following ? scroller.scrollHeight : top;
  renderAround();
}

/** What is beside the messages. */
function renderAround() {
  tabBar.hidden = !tabs.length;
  tabBar.replaceChildren(...tabs.map((id) => h("span", { className: `tab ${id === current ? "here" : ""}` },
    h("button", { type: "button", onclick: () => show(id), title: chats.get(id).title, "aria-current": id === current ? "page" : undefined },
      running.has(id) && h("i", { className: "spinner" }), h("span", { className: "name" }, chats.get(id).title)),
    button("close", "Close the tab", () => closeTab(id)))), button("plus", "New chat", () => show(null)));
  renderSidebar();
  updateComposer();
}

let due = false;
/** Show what an answer has become, at most once for each picture of the screen. */
function refreshLive(chat, message) {
  if (chat.id !== current || due) return;
  due = true;
  const draw = () => {
    due = false;
    if (seen?.message !== message) return;
    seen.update();
    if (following) scroller.scrollTop = scroller.scrollHeight;
  };
  // (A page that nobody sees gets no pictures; what it missed is shown at the end.)
  if (document.hidden) due = false;
  else requestAnimationFrame(draw);
}
// The time goes on also where no event comes.
setInterval(() => { if (seen && !document.hidden) seen.update(); }, 500);

function show(id, replace = false) {
  if (id && !chats.has(id)) id = null;
  if (id && !tabs.includes(id)) tabs.push(id);
  current = id;
  editing = null;
  following = true;
  const address = id ? `#/chat/${id}` : "#/";
  // (Going back must not lead forward again.)
  if (location.hash !== address) history[replace ? "replaceState" : "pushState"](null, "", address);
  if (narrow.matches) document.body.classList.remove("with-sidebar");
  render();
  if (matchMedia("(pointer: fine)").matches) input.focus();
}

function closeTab(id) {
  const at = tabs.indexOf(id);
  tabs.splice(at, 1);
  if (id === current) show(tabs[Math.min(at, tabs.length - 1)] ?? null);
  else render();
}

async function removeChat(chat) {
  if (!confirm(`Delete "${chat.title}"? This cannot be undone.`)) return;
  running.get(chat.id)?.control.abort();
  chats.delete(chat.id);
  store.remove(chat.id);
  if (tabs.includes(chat.id)) closeTab(chat.id);
  else render();
}

// ------------------------------------------------------------- the sidebar

const query = h("input", { type: "search", placeholder: "Search chats", "aria-label": "Search chats", oninput: () => renderSidebar() });
const chatList = h("div", { className: "chats" });
sidebar.append(h("header", {}, h("strong", {}, "ErtLM"), button("close", "Close", () => toggleSidebar(false))),
  h("button", { type: "button", className: "entry", onclick: () => show(null) }, icon("edit"), "New chat"), query, chatList);

function toggleSidebar(open = !document.body.classList.contains("with-sidebar"), search = false) {
  document.body.classList.toggle("with-sidebar", open);
  if (!narrow.matches) {
    settings.wide = open;
    keepSettings();
  }
  renderSidebar();
  if (open && search) query.focus();
}

function renderSidebar() {
  if (!document.body.classList.contains("with-sidebar")) return;
  const wanted = query.value.trim().toLowerCase();
  const matches = (chat) => !wanted || chat.title.toLowerCase().includes(wanted)
    || Object.values(chat.messages).some((message) => message.text.toLowerCase().includes(wanted));
  const found = [...chats.values()].filter(matches).sort((a, b) => b.updated - a.updated);
  chatList.replaceChildren(...found.map((chat) => h("div", { className: `chat ${chat.id === current ? "here" : ""}` },
    h("button", { type: "button", onclick: () => show(chat.id), title: chat.title }, running.has(chat.id) && h("i", { className: "spinner" }), h("span", { className: "name" }, chat.title)),
    button("edit", "Rename", () => {
      const title = prompt("Title of the chat", chat.title)?.trim();
      if (!title) return;
      chat.title = title.slice(0, 200);
      revise(chat);
      store.put(chat);
      render();
    }), button("trash", "Delete", () => removeChat(chat)))),
  ...(found.length ? [] : [h("p", { className: "muted" }, wanted ? "Nothing found." : "No chats yet.")]));
}

// ------------------------------------------------------- menus and dialogs

let menu = null;
function closeMenu() {
  if (menu?.contains(document.activeElement)) plus.focus();
  menu?.remove();
  menu = null;
}

function openMenu() {
  if (menu) return closeMenu();
  const choose = (thinking, effort) => () => {
    Object.assign(settings, { thinking, effort });
    keepSettings();
    closeMenu();
    updateComposer();
  };
  const option = (label, thinking, effort) => {
    const chosen = settings.thinking === thinking && settings.effort === effort;
    return h("button", { type: "button", role: "menuitemradio", "aria-checked": String(chosen), onclick: choose(thinking, effort) }, label, chosen && icon("check"));
  };
  menu = h("div", { className: "menu", role: "menu" },
    h("div", { className: "title" }, icon("bulb"), "Reasoning"),
    h("div", { className: "options" }, option("Default", null, null), option("Off", false, null), option("On", true, null),
      option("Low", true, "low"), option("Medium", true, "medium"), option("High", true, "high")),
    h("hr"),
    h("button", { type: "button", role: "menuitem", onclick: () => { closeMenu(); picker.click(); } }, icon("file"), "Add text files"),
    h("button", { type: "button", role: "menuitem", onclick: () => { closeMenu(); openSystem(); } }, icon("chat"), "System message"));
  menu.addEventListener("keydown", (event) => {
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const items = [...menu.querySelectorAll("button")];
    items.at((items.indexOf(document.activeElement) + step) % items.length).focus();
  });
  composer.append(menu);
  menu.querySelector("button").focus();
}
document.addEventListener("pointerdown", (event) => {
  if (menu && !menu.contains(event.target) && !plus.contains(event.target) && !bulb.contains(event.target)) closeMenu();
});

function dialog(name, kind, children, closed = () => {}) {
  const box = h("dialog", { className: kind, "aria-label": name }, button("close", "Close", () => box.close(), { className: "tool leave" }), children);
  box.addEventListener("click", (event) => { if (event.target === box) box.close(); });
  box.addEventListener("close", () => { box.remove(); closed(); });
  document.body.append(box);
  box.showModal();
  return box;
}

function openSystem() {
  const chat = chats.get(current);
  const area = h("textarea", { rows: 8, value: chat ? chat.system ?? "" : draftSystem ?? settings.system, "aria-label": "System message" });
  const box = dialog("System message", "small", [h("h2", {}, "System message"), h("p", { className: "muted" }, "Instructions for this chat."), area,
    h("div", { className: "row" }, h("span", { className: "space" }), h("button", {
      type: "button", className: "main", onclick: () => {
        if (chat) {
          chat.system = area.value;
          revise(chat);
          store.put(chat);
        } else {
          draftSystem = area.value;
        }
        box.close();
        render();
      },
    }, "Save"))]);
}

async function openModel() {
  const table = h("dl");
  const row = (name, value) => value !== null && value !== undefined && table.append(h("dt", {}, name), h("dd", {}, String(value)));
  dialog("Model", "small", [h("h2", {}, "Model"), table]);
  if (!model) return row("State", "No answer from the server");
  row("Name", model.name ?? model.id);
  row("Id", model.id);
  row("Architecture", model.architecture);
  row("Size", `${number(model.tensor_bytes / 2 ** 30, 2)} GiB`);
  row("Runs on", model.device);
  row("Context", `${number(model.context_length)} of ${number(model.trained_context_length)} tokens`);
  row("Vocabulary", number(model.vocabulary_size));
  row("ErtLM", model.server_version);
  try {
    const status = await (await ask("/api/v1/status")).json();
    const percent = (rate) => (rate === null ? null : `${number(rate * 100, 1)}%`);
    const speed = (value) => (value === null ? null : `${number(value, 1)} tokens/s`);
    table.append(h("dt", { className: "part" }, "Since the start"), h("dd", { className: "part" }, duration(status.uptime_seconds)));
    row("Answers", `${number(status.requests.completed)} (${number(status.pending)} running or waiting)`);
    row("Prompt tokens", number(status.prompt_tokens));
    row("Cache hit rate", percent(status.cache_hit_rate));
    row("Reading", speed(status.prompt_tokens_per_second));
    row("Generated tokens", number(status.generated_tokens));
    row("Generation", speed(status.generation_tokens_per_second));
    row("Guesses right", percent(status.draft_acceptance_rate));
  } catch (error) {
    row("State", error.message);
  }
}

function openSettings(note) {
  // (A key that was wrong is told where it was written.)
  if (document.querySelector("dialog.settings")) return toast(note, true);
  const field = (label, control, hint) => h("label", { className: "field" }, h("span", {}, label, hint && h("small", {}, hint)), control);
  const check = (label, name, hint) => field(label, h("input", { type: "checkbox", checked: settings[name], onchange: (event) => { settings[name] = event.target.checked; keepSettings(); render(); } }), hint);
  const usual = model?.sampler ?? {};
  const sampler = (label, name, step, hint) => field(label, h("input", {
    type: "number", step, min: name.endsWith("penalty") || name === "seed" ? undefined : 0, value: settings.sampler[name] ?? "",
    placeholder: usual[name] === undefined || usual[name] === null ? "random" : String(+Number(usual[name]).toFixed(4)),
    onchange: (event) => {
      const value = event.target.value;
      if (value === "") delete settings.sampler[name];
      else settings.sampler[name] = Number(value);
      keepSettings();
    },
  }), hint);
  const theme = h("select", { onchange: (event) => { settings.theme = event.target.value; keepSettings(); } },
    ["system", "light", "dark"].map((name) => h("option", { value: name, selected: settings.theme === name }, name[0].toUpperCase() + name.slice(1))));
  const key = h("input", { type: "password", value: settings.key, autocomplete: "off", onchange: (event) => { settings.key = event.target.value.trim(); keepSettings(); connect(); } });
  const pages = {
    General: [
      field("Theme", theme), field("API key", key, "Kept in this browser. Only for servers that ask for one."),
      field("System message", h("textarea", { rows: 3, value: settings.system, onchange: (event) => { settings.system = event.target.value; keepSettings(); } }), "For new chats."),
      check("Enter sends the message", "enterSends", "Otherwise Ctrl or ⌘ and Enter does."),
      check("Show statistics", "showStatistics", "Tokens, times and speeds below messages."), check("Show reasoning at once", "showReasoning"),
    ],
    Sampling: [
      h("p", { className: "muted" }, "What is left empty is as the server has it, which follows the model's makers."),
      sampler("Temperature", "temperature", 0.05, "0 always takes the most likely token."), sampler("Top K", "top_k", 1), sampler("Top P", "top_p", 0.01), sampler("Min P", "min_p", 0.01),
      sampler("Presence penalty", "presence_penalty", 0.1), sampler("Frequency penalty", "frequency_penalty", 0.1), sampler("Repetition penalty", "repetition_penalty", 0.05), sampler("Seed", "seed", 1),
      field("Most tokens of an answer", h("input", { type: "number", min: 1, step: 1, value: settings.maxTokens, placeholder: "no limit", onchange: (event) => { settings.maxTokens = event.target.value; keepSettings(); } })),
    ],
    Data: [
      h("p", { className: "muted" }, `${chats.size} chats are kept in this browser and nowhere else.`),
      h("div", { className: "row wrap" },
        h("button", { type: "button", className: "plain", onclick: exportChats }, "Export"), h("button", { type: "button", className: "plain", onclick: importChats }, "Import"),
        h("button", { type: "button", className: "plain danger", onclick: () => removeAll().then((gone) => gone && box.close()) }, "Delete all")),
    ],
  };
  const page = h("section");
  const names = h("nav", {}, Object.keys(pages).map((name) => h("button", { type: "button", onclick: () => turn(name) }, name)));
  const turn = (name) => {
    [...names.children].forEach((item) => item.setAttribute("aria-current", item.textContent === name ? "page" : "false"));
    page.replaceChildren(...pages[name]);
  };
  turn("General");
  const box = dialog("Settings", "settings", [h("h2", {}, "Settings"), typeof note === "string" && h("p", { className: "note error" }, note), h("div", { className: "sides" }, names, page)]);
  if (note) key.focus();
}

function exportChats() {
  const data = new Blob([JSON.stringify({ format: "ertlm-chats", version: 1, chats: [...chats.values()] }, null, 1)], { type: "application/json" });
  const address = URL.createObjectURL(data);
  h("a", { href: address, download: `ertlm-chats-${new Date().toISOString().slice(0, 10)}.json` }).click();
  setTimeout(() => URL.revokeObjectURL(address), 1000);
}

/** A chat from a file, with nothing in it but what a chat has. */
function readChat(raw) {
  const text = (value) => (typeof value === "string" ? value : "");
  const time = (value) => (Number.isFinite(value) ? value : Date.now());
  const plain = (value) => (value && typeof value === "object" && !Array.isArray(value)
    ? Object.fromEntries(Object.entries(value).filter(([, v]) => typeof v === "number" || v === null)) : undefined);
  // Numbers are only shown together.
  const has = (value, ...names) => (names.every((name) => Number.isFinite(value?.[name])) ? plain(value) : undefined);
  const kept = Object.create(null);
  for (const m of Object.values(raw.messages ?? {})) {
    if (typeof m?.id !== "string" || !["user", "assistant"].includes(m.role)) throw new Error("a message is not one");
    kept[m.id] = {
      id: m.id, parent: typeof m.parent === "string" ? m.parent : null, created: time(m.created), role: m.role, text: text(m.text), reasoning: text(m.reasoning),
      model: text(m.model), finish: text(m.finish), error: text(m.error),
      timings: has(m.timings, "generated_tokens", "generation_seconds"), prompt: has(m.prompt, "total", "prompt_seconds", "cached_tokens"),
      context: Number.isFinite(m.context) ? m.context : undefined,
      files: Array.isArray(m.files) ? m.files.map((file) => ({ name: text(file?.name), text: text(file?.text) })) : [],
    };
  }
  // Every message must lead to a first one.
  for (const start of Object.values(kept)) {
    const met = new Set();
    for (let m = start; m; m = kept[m.parent]) {
      if (met.has(m.id) || (m.parent && !kept[m.parent])) throw new Error("the messages do not follow each other");
      met.add(m.id);
    }
  }
  const leaf = typeof raw.leaf === "string" && kept[raw.leaf] ? raw.leaf : null;
  return { id: newId(), title: text(raw.title).slice(0, 200) || "Chat", created: time(raw.created), updated: time(raw.updated), system: text(raw.system), messages: { ...kept }, leaf };
}

function importChats() {
  const chooser = h("input", { type: "file", accept: "application/json,.json" });
  chooser.addEventListener("change", async () => {
    try {
      const data = JSON.parse(await chooser.files[0].text());
      if (data?.format !== "ertlm-chats" || data.version !== 1 || !Array.isArray(data.chats)) throw new Error("it was not exported from here");
      const read = data.chats.map(readChat);
      for (const chat of read) {
        chats.set(chat.id, chat);
        await store.put(chat);
      }
      toast(`${read.length} chats were added.`);
      render();
    } catch (error) {
      toast(`The file cannot be read: ${error.message}`, true);
    }
  });
  chooser.click();
}

async function removeAll() {
  if (!confirm(`Delete all ${chats.size} chats? This cannot be undone.`)) return false;
  const gone = [...chats.keys()];
  chats.clear();
  tabs = [];
  running.forEach((live) => live.control.abort());
  show(null);
  for (const id of gone) await store.remove(id);
  return true;
}

function toast(text, bad = false) {
  const note = h("div", { className: `toast ${bad ? "bad" : ""}` }, icon(bad ? "close" : "check"), text);
  toasts.append(note);
  setTimeout(() => note.remove(), bad ? 7000 : 3000);
}

// ------------------------------------------------------------------- input

/** Larger files hold more than a context does. */
const LARGEST_FILE = 4 * 2 ** 20;

async function addFiles(chosen) {
  for (const file of chosen) {
    if (file.size > LARGEST_FILE) {
      toast(`${file.name} is larger than ${LARGEST_FILE >> 20} MiB.`, true);
      continue;
    }
    try {
      const text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
      if (text.includes("\0")) throw new Error();
      files.push({ name: file.name, text });
    } catch {
      toast(`${file.name} is not a text file. The models here only read text.`, true);
    }
  }
  updateComposer();
}

/** Whether a key is part of writing a word with an input method: then it is not for the page. */
const composing = (event) => event.isComposing || event.keyCode === 229;

picker.addEventListener("change", () => { addFiles([...picker.files]); picker.value = ""; });
input.addEventListener("input", resizeInput);
input.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || composing(event) || event.shiftKey) return;
  if (settings.enterSends || event.metaKey || event.ctrlKey) {
    event.preventDefault();
    send();
  }
});
input.addEventListener("paste", (event) => {
  // (Tables are often copied as text and as a picture of it.)
  if (event.clipboardData.files.length && !event.clipboardData.types.includes("text/plain")) {
    event.preventDefault();
    addFiles([...event.clipboardData.files]);
  }
});
composer.addEventListener("submit", (event) => { event.preventDefault(); send(); });
composer.addEventListener("click", (event) => { if (event.target === composer) input.focus(); });
sendButton.addEventListener("click", () => {
  const live = running.get(current);
  if (live) live.control.abort();
  else send();
});
const bringsFiles = (event) => event.dataTransfer?.types.includes("Files");
addEventListener("dragover", (event) => {
  if (!bringsFiles(event)) return;
  event.preventDefault();
  document.body.classList.add("dropping");
});
addEventListener("dragleave", (event) => { if (!event.relatedTarget) document.body.classList.remove("dropping"); });
addEventListener("drop", (event) => {
  if (!bringsFiles(event)) return;
  event.preventDefault();
  document.body.classList.remove("dropping");
  addFiles([...event.dataTransfer.files]);
});
addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeMenu();
  // (Ctrl+K deletes to the end of a line on Apple's systems.)
  const apple = /Mac|iP(hone|ad)/.test(navigator.platform);
  if ((apple ? event.metaKey : event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    toggleSidebar(true, true);
  }
});
const fromAddress = () => show(/^#\/chat\/([\w-]+)$/.exec(location.hash)?.[1] ?? null, true);
addEventListener("popstate", fromAddress);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) return;
  seen?.update();
  // The server may have been started again meanwhile, with another model.
  connect(true);
});
setInterval(() => { if (!model && !document.hidden) connect(true); }, 5000);

async function connect(quiet = false) {
  try {
    model = await (await ask("/api/v1/model")).json();
    greeting.lastChild.textContent = model.chat ? "Type a message or upload files to get started" : "This model has no chat template: it only continues text, through the HTTP APIs.";
  } catch (error) {
    model = null;
    if (quiet) return updateComposer();
    if (error.status === 401) openSettings("The server asks for an API key.");
    else toast(error.message, true);
  }
  updateComposer();
}

readSettings();
applySettings();
document.body.append(rail, sidebar, h("div", { className: "page" }, tabBar, scroller, h("footer", {}, composer)), toasts);
document.body.classList.toggle("with-sidebar", settings.wide && innerWidth > 900);
await store.open();
try {
  for (const chat of await store.all()) {
    chats.set(chat.id, chat);
    store.known.add(chat.id);
  }
} catch (error) {
  toast(`The chats cannot be read: ${error?.message ?? error}`, true);
}
fromAddress();
await connect();
