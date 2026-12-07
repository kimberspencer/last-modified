// Runs the language model off the main thread so the page stays responsive.
// All model files come from public Hugging Face URLs (no login, no token).

import {
  env,
  AutoTokenizer,
  AutoModelForCausalLM,
  TextStreamer,
  InterruptableStoppingCriteria,
  ModelRegistry,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

// Files are saved in the browser's Cache Storage under this name,
// so the model is downloaded once and loaded from the device after that.
env.useBrowserCache = true;
env.allowLocalModels = false;
const CACHE_NAME = env.cacheKey; // "transformers-cache"

// Keep the conversation small: this many tokens at most for the whole prompt
// (instructions + examples + recent history + new message).
const PROMPT_TOKEN_BUDGET = 1536;
const MAX_NEW_TOKENS = 96;

// The page sends the chosen model with each request:
// { id: "onnx-community/...", chatOptions: { ...extra chat-template options } }
let tokenizer = null;
let model = null;
let loaded = null; // the model description that `model` was loaded from
let backend = null; // { device, dtype }
const stopper = new InterruptableStoppingCriteria();

async function pickBackend() {
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        // q4f16 is smaller and faster but needs 16-bit float support on the GPU.
        return { device: "webgpu", dtype: adapter.features.has("shader-f16") ? "q4f16" : "q4" };
      }
    }
  } catch (_) { /* fall through to WASM */ }
  return { device: "wasm", dtype: "q8" };
}

// Saved files belonging to one model have "/<model id>/" in their URL.
const belongsTo = (url, id) => url.includes(`/${id}/`);

// Bytes saved on this device: in total, and for each model id given.
async function cacheBytes(ids = []) {
  const out = { total: 0, byModel: Object.fromEntries(ids.map((id) => [id, 0])) };
  if (!("caches" in self)) return out;
  const cache = await caches.open(CACHE_NAME);
  for (const req of await cache.keys()) {
    const res = await cache.match(req);
    const len = Number(res?.headers.get("content-length"));
    const size = Number.isFinite(len) && len > 0 ? len : (await res.clone().blob()).size;
    out.total += size;
    for (const id of ids) if (belongsTo(req.url, id)) out.byModel[id] += size;
  }
  return out;
}

async function status({ spec, allIds }) {
  backend ??= await pickBackend();
  let cached = false;
  try {
    cached = await ModelRegistry.is_cached(spec.id, { dtype: backend.dtype, device: backend.device });
  } catch (_) { /* treat as not cached */ }
  self.postMessage({
    type: "status",
    id: spec.id,
    backend,
    cached,
    bytes: await cacheBytes(allIds),
    loaded: loaded?.id === spec.id && !!model,
  });
}

async function unload() {
  try { await model?.dispose?.(); } catch (_) { /* ignore */ }
  model = null;
  tokenizer = null;
  loaded = null;
}

async function load({ spec, allIds }) {
  backend ??= await pickBackend();
  if (loaded && loaded.id !== spec.id) await unload();
  const progress_callback = (p) => {
    if (p.status === "progress_total") {
      self.postMessage({ type: "progress", loaded: p.loaded, total: p.total, progress: p.progress });
    }
  };
  try {
    tokenizer ??= await AutoTokenizer.from_pretrained(spec.id, { progress_callback });
    try {
      model = await AutoModelForCausalLM.from_pretrained(spec.id, { ...backend, progress_callback });
    } catch (gpuErr) {
      if (backend.device !== "webgpu") throw gpuErr;
      // WebGPU is advertised but did not work (old driver, blocklisted GPU...). Use WASM instead.
      self.postMessage({ type: "notice", text: "WebGPU did not start on this device. Switching to WASM (slower, and a different download)." });
      backend = { device: "wasm", dtype: "q8" };
      model = await AutoModelForCausalLM.from_pretrained(spec.id, { ...backend, progress_callback });
    }
    loaded = spec;
    // Warm-up so the first real reply is not slowed by shader compilation.
    self.postMessage({ type: "warming", backend });
    const warm = tokenizer("a");
    await model.generate({ ...warm, max_new_tokens: 1 });
    self.postMessage({ type: "ready", id: spec.id, backend, bytes: await cacheBytes(allIds) });
  } catch (err) {
    self.postMessage({ type: "error", text: String(err?.message || err) });
  }
}

function buildMessages(persona, history, userText) {
  const msgs = [{ role: "system", content: persona.system }];
  for (const [u, a] of persona.examples) {
    msgs.push({ role: "user", content: u }, { role: "assistant", content: a });
  }
  for (const m of history) msgs.push(m);
  const reminder = persona.reminder ? `\n\n${persona.reminder}` : "";
  msgs.push({ role: "user", content: userText + reminder });
  return msgs;
}

function encode(msgs) {
  return tokenizer.apply_chat_template(msgs, {
    add_generation_prompt: true,
    return_dict: true,
    ...(loaded?.chatOptions || {}), // e.g. Qwen3: enable_thinking: false
  });
}

async function generate({ persona, history, userText }) {
  if (!model) return;
  // Drop the oldest exchanges until the prompt fits the budget.
  let kept = history.slice();
  let inputs = encode(buildMessages(persona, kept, userText));
  let dropped = 0;
  while (inputs.input_ids.dims[1] > PROMPT_TOKEN_BUDGET && kept.length >= 2) {
    kept = kept.slice(2);
    dropped += 1;
    inputs = encode(buildMessages(persona, kept, userText));
  }
  const promptTokens = inputs.input_ids.dims[1];

  let text = "";
  let newTokens = 0;
  let firstTokenAt = 0;
  const start = performance.now();
  const streamer = new TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      text += chunk;
      self.postMessage({ type: "chunk", text });
    },
    token_callback_function: () => {
      newTokens += 1;
      if (!firstTokenAt) firstTokenAt = performance.now();
    },
  });

  stopper.reset();
  try {
    await model.generate({
      ...inputs,
      max_new_tokens: MAX_NEW_TOKENS,
      do_sample: true,
      temperature: 0.6,
      top_p: 0.9,
      top_k: 20,
      repetition_penalty: 1.1,
      streamer,
      stopping_criteria: stopper,
    });
  } catch (err) {
    self.postMessage({ type: "error", text: String(err?.message || err) });
    return;
  }
  const end = performance.now();
  const genSeconds = firstTokenAt ? (end - firstTokenAt) / 1000 : 0;
  self.postMessage({
    type: "done",
    text,
    usage: {
      promptTokens,
      newTokens,
      budget: PROMPT_TOKEN_BUDGET,
      maxNew: MAX_NEW_TOKENS,
      keptTurns: kept.length / 2,
      droppedTurns: dropped,
      tokensPerSecond: genSeconds > 0 && newTokens > 1 ? (newTokens - 1) / genSeconds : 0,
      seconds: (end - start) / 1000,
    },
    keptHistoryLength: kept.length,
  });
}

// Remove one model's files. If no model is left after that, remove the whole
// cache, which also clears the WebAssembly runtime files saved alongside.
async function removeFromDevice({ spec, allIds }) {
  if (loaded?.id === spec.id) await unload();
  let removed = 0;
  let everything = false;
  if ("caches" in self) {
    const cache = await caches.open(CACHE_NAME);
    for (const req of await cache.keys()) {
      if (belongsTo(req.url, spec.id) && (await cache.delete(req))) removed += 1;
    }
    const left = await cache.keys();
    if (!left.some((req) => allIds.some((id) => belongsTo(req.url, id)))) {
      everything = await caches.delete(CACHE_NAME);
    }
  }
  self.postMessage({ type: "removed", id: spec.id, removed, everything });
}

self.addEventListener("message", (e) => {
  const msg = e.data;
  if (msg.type === "status") status(msg);
  else if (msg.type === "load") load(msg);
  else if (msg.type === "unload") unload();
  else if (msg.type === "generate") generate(msg);
  else if (msg.type === "stop") stopper.interrupt();
  else if (msg.type === "remove") removeFromDevice(msg);
});
