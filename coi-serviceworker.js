/*
 * GitHub Pages cannot send the two headers a browser needs before it allows
 * several processor threads. This service worker adds them. The page only
 * installs it on computers where the graphics card cannot be used.
 * It has to stay in the root folder to cover the whole site.
 */
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET' || (req.cache === 'only-if-cached' && req.mode !== 'same-origin')) return;
  const request = req.mode === 'no-cors' ? new Request(req, { credentials: 'omit' }) : req;

  event.respondWith(fetch(request).then((res) => {
    if (res.status === 0) return res;
    const headers = new Headers(res.headers);
    headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
  }));
});
