self.addEventListener('install', event => {
  event.waitUntil(
    caches.open('enviro-cache').then(cache => cache.addAll([
      '/',
      '/static/manifest.json',
      '/static/icon.png'
    ]))
  );
});

self.addEventListener('fetch', event => {
  event.respondWith(
    caches.match(event.request).then(response => response || fetch(event.request))
  );
});
