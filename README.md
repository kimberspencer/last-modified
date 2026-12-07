# Last Modified

The ghost of a university department home page, last modified March 14, 2014, still haunting its old URL. A single-page app that runs a small language model **entirely in the visitor's browser** with [Transformers.js](https://github.com/huggingface/transformers.js). It uses WebGPU when available and falls back to WASM.

The university, Marrowfield State University, is fictional.

## Files

| File | What it is |
| --- | --- |
| [`character.md`](character.md) | **The character.** Voice, rules, example exchanges, the per-message reminder, fallback lines, greeting, and the university name. Edit it on GitHub; the page reads it every time it loads. |
| `index.html` | The page: a 2014-style department home page with the chat window. |
| `app.js` | Reads `character.md`, runs the chat window, cleans up replies, keeps history short, shows token usage. |
| `worker.js` | Loads and runs the model in a Web Worker so the page stays responsive. |
| `coi-sw.js` | A small service worker that makes GitHub Pages behave like a better-configured server (see below). |
| `.nojekyll` | Tells GitHub Pages to publish the files as they are, without running Jekyll. |

### Editing the character

Open `character.md` on GitHub, click the pencil, edit, commit. Keep the `## ` headings as they are; the app finds sections by their headings. Notes are at the top of the file.

- **Who / How it talks / What it knows / Rules** become the model's instructions.
- **Examples** become earlier turns of the conversation. Use `Visitor:` and `Last Modified:` lines.
- **Reminder** is appended to each visitor message. It does the most to keep a small model in character.
- **Fallback lines** replace a reply that breaks the rules (code, lists, "let me know if you need help").

The sidebar event box and footer in `index.html` are fixed page decoration. If you change the symposium in `character.md`, update the sidebar too.

## The model

**Chosen: [`onnx-community/Qwen3-0.6B-ONNX`](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX)**. Its download size depends on the visitor's browser:

| Browser can use | Build | Download |
| --- | --- | --- |
| WebGPU with 16-bit floats (most recent Chrome/Edge on desktop) | `q4f16` | **~580 MB** (570 MB weights + ~9 MB tokenizer/config) |
| WebGPU without 16-bit floats | `q4` | ~930 MB |
| No WebGPU (WASM on the CPU) | `q8` | ~630 MB |

The download happens once. Files are kept in the browser's Cache Storage (`transformers-cache`) and loaded from there on later visits. The **Remove model from this device** button deletes that cache.

### Candidates considered

All from the [onnx-community](https://huggingface.co/onnx-community) organization, all public (no login). Sizes are the 4-bit WebGPU weights file.

| Model | Download | Result with this character |
| --- | --- | --- |
| [SmolLM2-360M-Instruct](https://huggingface.co/onnx-community/SmolLM2-360M-Instruct-ONNX) | 272 MB | Smallest and fastest. Broke character on most off-script questions: wrote bullet lists, called itself "here to help," made up last-modified dates. |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct-ONNX) | 483 MB | Better at the date, but wrote code and step-by-step application advice on request, and praised the new house ("a grand masterpiece"). |
| **[Qwen3-0.6B](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX)** | **570 MB** | **Stayed a webpage in every test.** Never wrote code, never knew anything after 2014, used the symposium details unprompted. Weaknesses: tacks on "Let me know if you need help!" and is less petty than the examples. The app filters out the first; the second is the cost of the size. |

Also tested and rejected: Gemma 3 270M (273 MB; wrote code and PhD application guides) and, at about twice the size, Gemma 3 1B (763 MB) and Llama 3.2 1B (1.09 GB). Both had more attitude but leaked knowledge from after 2014, such as who won the 2020 election.

**Tradeoff:** below ~0.6B parameters, models of this kind follow the examples' tone but drop the rules as soon as a visitor asks for something off-script. Qwen3-0.6B is the smallest one tested that kept the frame. A 1B model adds roughly 200–500 MB and gives a livelier voice, but it no longer knows only 2014.

### Testing tools on the page

- **Model picker.** Visitors can choose Qwen3-0.6B (the default) or SmolLM2-360M-Instruct (about 280 MB with WebGPU, 370 MB with WASM). Each option shows its download size for the visitor's browser. The choice is remembered. Switching unloads the old model and starts the conversation over; both models can stay saved on the device, and **Remove model from this device** removes only the selected one. To add or change models, edit the `MODELS` list at the top of `app.js`.
- **Show raw output.** Shows each reply exactly as the model wrote it, under the cleaned version, with a note saying whether cleanup changed it or replaced it with a fallback line. The setting is remembered.

### How the app keeps a small model in character

- The character's examples are sent as real earlier turns, not just described.
- A short in-character reminder is appended to the newest visitor message only.
- Qwen3's "thinking" mode is turned off (`enable_thinking: false`).
- Each reply is cleaned up: code becomes a fallback line; lists, emojis, stage directions, and help-desk sentences are removed; it is cut to three sentences; sentences repeated from earlier replies are dropped.

### Keeping the context short

- At most the last **4 exchanges** are kept.
- The whole prompt (instructions + examples + history + new message) is capped at **1,536 tokens**. The oldest exchanges are dropped first if needed.
- Replies are capped at **96 tokens**.
- The page shows the prompt size, reply size, session total, history kept, speed, and space used on the device.

## Running it

`character.md` is loaded with `fetch`, so the page must be served over HTTP; opening `index.html` as a file will not work. There is no build step.

### GitHub Pages

Settings → Pages → **Deploy from a branch** → `main` and `/ (root)`. The site is then at `https://<user>.github.io/last-modified/`. All paths are relative, so it works from that subfolder or any other.

GitHub Pages can't send custom headers, and it lets browsers cache every file for 10 minutes. `coi-sw.js` works around both:

- **Faster WASM.** Without two security headers (`Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy`), browsers limit WebAssembly to one CPU thread. The service worker adds them, which lets the WASM fallback use up to 4 threads; in testing on a 4-core machine it was about 25% faster. WebGPU visitors are unaffected. The page reloads itself once on a visitor's first visit to switch this on.
- **Edits show up right away.** The service worker asks GitHub for the site's own files on every load, so a commit to `character.md` or the code reaches visitors as soon as Pages finishes deploying (usually under a minute) instead of up to 10 minutes later, and visitors never get a mix of old and new files.

The service worker only touches this site's own small files. The model download (Hugging Face) and the Transformers.js library (jsDelivr) go straight to the network.

### Locally

`python3 -m http.server 8000`, then open http://localhost:8000.

Transformers.js 4.3.2 loads from jsDelivr, and model files come from public `huggingface.co/onnx-community/...` URLs. Nothing the visitor types leaves the browser.
