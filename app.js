// Main page script: reads character.md, drives the chat window, talks to worker.js.

const CHARACTER_FILE = "character.md";

// Download sizes for onnx-community/Qwen3-0.6B-ONNX (weights + tokenizer/config),
// by which build the visitor's browser will use. The progress bar shows exact bytes.
const SIZE_LABEL = {
  "webgpu:q4f16": "about 580 MB",
  "webgpu:q4": "about 930 MB",
  "wasm:q8": "about 630 MB",
};
const BACKEND_LABEL = {
  webgpu: "WebGPU (your graphics card)",
  wasm: "WASM (your processor)",
};

// Keep only the most recent exchanges. The worker also trims by token count.
const MAX_HISTORY_EXCHANGES = 4;

const $ = (id) => document.getElementById(id);
const els = {
  log: $("chat-log"),
  form: $("chat-form"),
  input: $("chat-input"),
  send: $("send-btn"),
  stop: $("stop-btn"),
  download: $("download-btn"),
  remove: $("remove-btn"),
  bar: $("progress-bar"),
  barWrap: $("progress-wrap"),
  barText: $("progress-text"),
  modelStatus: $("model-status"),
  sizeNote: $("size-note"),
  backendNote: $("backend-note"),
  stats: {
    prompt: $("stat-prompt"),
    reply: $("stat-reply"),
    total: $("stat-total"),
    history: $("stat-history"),
    speed: $("stat-speed"),
    storage: $("stat-storage"),
  },
};

let persona = null;
let history = []; // [{role, content}, ...] cleaned, in-character turns only
let busy = false;
let ready = false;
let sessionTokens = 0;
let liveBubble = null;
let fallbackIndex = 0;

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

/* ---------- character file ---------- */

function parseCharacter(md) {
  md = md.replace(/<!--[\s\S]*?-->/g, "");
  const sections = {};
  const parts = md.split(/^##[ \t]+(.+?)[ \t]*$/m);
  for (let i = 1; i < parts.length; i += 2) {
    sections[parts[i].trim().toLowerCase()] = parts[i + 1].trim();
  }
  const name = sections["name"] || "Last Modified";
  const system = [
    sections["who"],
    sections["how it talks"] && `How you talk: ${sections["how it talks"]}`,
    sections["what it knows"] && `What you know: ${sections["what it knows"]}`,
    sections["rules"] && `Rules: ${sections["rules"]}`,
  ].filter(Boolean).join("\n\n") + `\n\nYour name is "${name}".`;

  const examples = [];
  let pending = null;
  const speaker = new RegExp(`^(Visitor|${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})\\s*:\\s*(.*)$`, "i");
  for (const line of (sections["examples"] || "").split(/\r?\n/)) {
    const m = line.trim().match(speaker);
    if (!m) continue;
    if (m[1].toLowerCase() === "visitor") pending = m[2].trim();
    else if (pending !== null) { examples.push([pending, m[2].trim()]); pending = null; }
  }

  const fallbacks = (sections["fallback lines"] || "")
    .split(/\r?\n/).map((l) => l.replace(/^\s*[-*]\s*/, "").trim()).filter(Boolean);

  return {
    name,
    university: sections["university"] || "",
    greeting: sections["greeting"] || "",
    reminder: sections["reminder"] || "",
    system,
    examples,
    fallbacks: fallbacks.length ? fallbacks : ["Last modified March 14, 2014. That is all I have to say."],
  };
}

/* ---------- keep small-model output in character ---------- */

const HELP_DESK = /let me know|how (can|may) i (help|assist)|(happy|glad) to (help|assist)|i('|’)m (here|ready) to (help|assist)|feel free|as an ai|language model|hope (this|that) helps|anything else|here (are|is) (some|a few|three|two|\d)|^let me (check|see|think)|^sure[,!.]|^certainly|^of course[,!.]/i;

function cleanReply(raw, alreadySaid = new Set()) {
  let t = raw.replace(/<think>[\s\S]*?(<\/think>|$)/g, "");
  if (/```|^\s*(def |function |import |class )/m.test(t)) return null; // code: never in character
  t = t
    .replace(/(\*\*|__)(.+?)\1/g, "$2")              // **bold** -> plain text
    .replace(/\*([^*\n]{1,120})\*/g, (m, inner) =>  // *"Title"* keeps the words; *sighs* is a stage direction
      /^["“'A-Z]/.test(inner.trim()) && inner.trim().split(/\s+/).length <= 5 ? inner : " ")
    .replace(/\*/g, "")
    .replace(/\[[^\]\n]{1,120}\]/g, " ")           // [stage directions]
    .replace(/\([^)\n]{1,120}\)/g, " ")            // (asides)
    .replace(/\p{Extended_Pictographic}|️|‍/gu, "") // emojis
    .replace(/^\s*(?:[-*•]|\d+[.)])\s+/gm, "")     // list markers
    .replace(/^\s*last modified\s*:\s*/i, "")      // speaker label echo
    .replace(/\s*\n+\s*/g, " ")
    .replace(/\s{2,}/g, " ")
    .trim();
  const sentences = (t.match(/[^.!?]+[.!?]+["”’)]*|[^.!?]+$/g) || [])
    .map((s) => s.trim())
    .filter((s) => s && !HELP_DESK.test(s) && !alreadySaid.has(norm(s)));
  const out = sentences.slice(0, 3).join(" ").trim();
  return out.length > 1 ? out : null;
}

// Small models like to repeat their last reply word for word. Track what was said.
const norm = (s) => s.toLowerCase().replace(/[^a-z0-9 ]/g, "").replace(/\s+/g, " ").trim();
function sentencesSaid() {
  const said = new Set();
  for (const m of history) {
    if (m.role !== "assistant") continue;
    for (const s of m.content.match(/[^.!?]+[.!?]+["”’)]*|[^.!?]+$/g) || []) said.add(norm(s));
  }
  // The date is the character's catchphrase: always allowed.
  for (const s of [...said]) if (/last modified/.test(s) && s.split(" ").length <= 8) said.delete(s);
  return said;
}

function nextFallback() {
  const line = persona.fallbacks[fallbackIndex % persona.fallbacks.length];
  fallbackIndex += 1;
  return line;
}

/* ---------- chat window ---------- */

function timeStamp() {
  return new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

function addMessage(who, text, cls) {
  const row = document.createElement("div");
  row.className = `msg ${cls}`;
  const head = document.createElement("div");
  head.className = "msg-head";
  head.textContent = `${who} — ${cls === "page" ? "posted 3/14/2014" : timeStamp()}`;
  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = text;
  row.append(head, body);
  els.log.append(row);
  els.log.scrollTop = els.log.scrollHeight;
  return body;
}

function addSystemNote(text) {
  const p = document.createElement("div");
  p.className = "msg note";
  p.textContent = text;
  els.log.append(p);
  els.log.scrollTop = els.log.scrollHeight;
}

function setBusy(b) {
  busy = b;
  els.send.disabled = b || !ready;
  els.input.disabled = !ready;
  els.stop.hidden = !b;
}

function fmtBytes(n) {
  if (!n) return "0 MB";
  return n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${Math.round(n / 1e6)} MB`;
}

function updateStorage(bytes) {
  els.stats.storage.textContent = bytes ? fmtBytes(bytes) : "nothing saved";
  els.remove.disabled = !bytes && !ready;
}

/* ---------- worker messages ---------- */

worker.addEventListener("message", (e) => {
  const m = e.data;
  switch (m.type) {
    case "status": {
      const key = `${m.backend.device}:${m.backend.dtype}`;
      els.backendNote.textContent = `This browser will use ${BACKEND_LABEL[m.backend.device]}.`;
      els.sizeNote.textContent = SIZE_LABEL[key] || "";
      updateStorage(m.bytes);
      if (m.cached) {
        els.download.textContent = "Load model (already on this device)";
        els.modelStatus.textContent = "The model is saved on this device. Loading it needs no download.";
      } else {
        els.download.textContent = `Download model (${SIZE_LABEL[key] || "about 600 MB"})`;
        els.modelStatus.textContent = "Not downloaded yet.";
      }
      els.download.disabled = false;
      break;
    }
    case "progress": {
      els.barWrap.hidden = false;
      const pct = Math.max(0, Math.min(100, m.progress || 0));
      els.bar.value = pct;
      els.barText.textContent = `${pct.toFixed(0)}% (${fmtBytes(m.loaded)} of ${fmtBytes(m.total)})`;
      break;
    }
    case "notice":
      addSystemNote(m.text);
      break;
    case "warming":
      els.bar.value = 100;
      els.barText.textContent = "Downloaded. Starting the model…";
      els.modelStatus.textContent = `Starting on ${BACKEND_LABEL[m.backend.device]}…`;
      break;
    case "ready":
      ready = true;
      els.barText.textContent = "Ready.";
      els.modelStatus.textContent = `Running on this device with ${BACKEND_LABEL[m.backend.device]}.`;
      els.download.textContent = "Model loaded";
      els.download.disabled = true;
      updateStorage(m.bytes);
      els.remove.disabled = false;
      setBusy(false);
      els.input.placeholder = "Type a message to the department…";
      els.input.focus();
      break;
    case "chunk": {
      if (!liveBubble) break;
      liveBubble.textContent = cleanReply(m.text, saidBefore) || "…";
      els.log.scrollTop = els.log.scrollHeight;
      break;
    }
    case "done": {
      const reply = cleanReply(m.text, saidBefore) || nextFallback();
      if (liveBubble) liveBubble.textContent = reply;
      liveBubble = null;
      // The worker may have trimmed old turns to fit; mirror that, then add this exchange.
      history = history.slice(history.length - m.keptHistoryLength);
      history.push({ role: "user", content: pendingUserText }, { role: "assistant", content: reply });
      history = history.slice(-MAX_HISTORY_EXCHANGES * 2);
      const u = m.usage;
      sessionTokens += u.promptTokens + u.newTokens;
      els.stats.prompt.textContent = `${u.promptTokens.toLocaleString()} of ${u.budget.toLocaleString()} max`;
      els.stats.reply.textContent = `${u.newTokens} of ${u.maxNew} max`;
      els.stats.total.textContent = sessionTokens.toLocaleString();
      els.stats.history.textContent = `${history.length / 2} of ${MAX_HISTORY_EXCHANGES} exchanges kept`;
      els.stats.speed.textContent = u.tokensPerSecond ? `${u.tokensPerSecond.toFixed(1)} tokens/sec` : "—";
      setBusy(false);
      els.input.focus();
      break;
    }
    case "removed":
      ready = false;
      history = [];
      els.download.disabled = false;
      els.barWrap.hidden = true;
      els.bar.value = 0;
      setBusy(false);
      els.input.placeholder = "Download the model to chat.";
      addSystemNote(m.removed
        ? "The model was removed from this device. Download it again to keep chatting."
        : "Nothing was saved on this device.");
      worker.postMessage({ type: "status" });
      break;
    case "error":
      liveBubble = null;
      setBusy(false);
      els.download.disabled = ready;
      els.modelStatus.textContent = "Something went wrong.";
      addSystemNote(`Error: ${m.text}`);
      break;
  }
});

/* ---------- controls ---------- */

let pendingUserText = "";
let saidBefore = new Set();

els.download.addEventListener("click", () => {
  els.download.disabled = true;
  // Ask the browser not to evict the saved model when space runs low.
  navigator.storage?.persist?.().catch(() => {});
  els.barWrap.hidden = false;
  els.barText.textContent = "Starting…";
  els.modelStatus.textContent = "Downloading…";
  worker.postMessage({ type: "load" });
});

els.remove.addEventListener("click", () => {
  if (!confirm("Remove the downloaded model from this device? You can download it again later.")) return;
  els.remove.disabled = true;
  worker.postMessage({ type: "remove" });
});

els.stop.addEventListener("click", () => worker.postMessage({ type: "stop" }));

els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = els.input.value.trim();
  if (!text || busy || !ready) return;
  els.input.value = "";
  addMessage("Visitor", text, "visitor");
  liveBubble = addMessage(persona.name, "…", "page");
  pendingUserText = text;
  saidBefore = sentencesSaid();
  setBusy(true);
  worker.postMessage({ type: "generate", persona, history, userText: text });
});

els.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    els.form.requestSubmit();
  }
});

// The 2014 navigation links are decoration: everything they pointed to went to the new house.
document.querySelectorAll('a[aria-disabled="true"], a[href="#"]').forEach((a) =>
  a.addEventListener("click", (e) => e.preventDefault()));

/* ---------- start ---------- */

(async function init() {
  try {
    const res = await fetch(CHARACTER_FILE, { cache: "no-cache" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    persona = parseCharacter(await res.text());
  } catch (err) {
    addSystemNote(`Could not read ${CHARACTER_FILE} (${err.message}). Open this page from a web server or GitHub Pages, not straight from a file on disk.`);
    return;
  }
  if (persona.university) {
    document.querySelectorAll("[data-university]").forEach((n) => (n.textContent = persona.university));
    document.title = `Department of English | ${persona.university}`;
  }
  if (persona.greeting) addMessage(persona.name, persona.greeting, "page");
  setBusy(false);
  worker.postMessage({ type: "status" });
})();
