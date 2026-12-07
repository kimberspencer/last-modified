// Cross-origin isolation for GitHub Pages.
//
// GitHub Pages cannot send custom HTTP headers. Without these two headers
// the browser will not let WebAssembly use more than one CPU thread, so the
// WASM fallback (visitors without WebGPU) runs much slower.
//
// This service worker adds the headers to the site's own files only.
// Requests to other sites (the model download from Hugging Face, the
// Transformers.js library from jsDelivr) are not touched and go straight
// to the network. Those are CORS requests, which these headers allow.

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (new URL(request.url).origin !== self.location.origin) return;
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;

  // GitHub Pages lets browsers cache files for 10 minutes. Check this site's own
  // small files with the server each time (a quick "not modified" when unchanged),
  // so an edit to index.html, app.js, worker.js or character.md shows up at once
  // and the page never mixes new and old files. Page loads are left as they are.
  const fresh = request.mode === "navigate" ? fetch(request) : fetch(request, { cache: "no-cache" });

  event.respondWith(
    fresh.then((response) => {
      if (response.status === 0) return response; // opaque: leave as is
      const headers = new Headers(response.headers);
      headers.set("Cross-Origin-Opener-Policy", "same-origin");
      headers.set("Cross-Origin-Embedder-Policy", "require-corp");
      // Without this the browser's in-memory cache reuses scripts for 10 minutes
      // without asking this service worker.
      headers.set("Cache-Control", "no-cache");
      return new Response(response.body, {
        status: response.status,
        statusText: response.statusText,
        headers,
      });
    })
  );
});
