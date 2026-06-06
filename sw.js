// CARNALL-STARS3X Service Worker v4
// NETWORK-FIRST for HTML (always fresh), cache icons/manifest only

const CACHE_NAME = 'stars3x-v4';

// Only cache static assets — NEVER cache the HTML page
const STATIC_ASSETS = [
  '/manifest.json',
  '/icon-192.png',
  '/icon-512.png'
];

self.addEventListener('install', e => {
  e.waitUntil(
    caches.open(CACHE_NAME).then(cache => cache.addAll(STATIC_ASSETS))
  );
  self.skipWaiting();
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE_NAME).map(k => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);

  // HTML page — ALWAYS network, never cache (so edits show instantly)
  if (url.pathname === '/' || e.request.mode === 'navigate') {
    return; // browser handles it — no SW interference
  }

  // API, SSE, dynamic routes — always network
  if (url.pathname.startsWith('/api/') ||
      url.pathname.startsWith('/agents/') ||
      url.pathname.startsWith('/tasks') ||
      url.pathname.startsWith('/activity') ||
      url.pathname.startsWith('/action/') ||
      url.pathname.startsWith('/send') ||
      url.pathname.startsWith('/speak') ||
      url.pathname.startsWith('/shutdown/') ||
      url.pathname.startsWith('/launch')) {
    return;
  }

  // Static assets only — cache with network update
  e.respondWith(
    caches.match(e.request).then(cached => {
      const fetchPromise = fetch(e.request).then(response => {
        if (response.ok) {
          const clone = response.clone();
          caches.open(CACHE_NAME).then(cache => cache.put(e.request, clone));
        }
        return response;
      }).catch(() => cached);
      return cached || fetchPromise;
    })
  );
});
