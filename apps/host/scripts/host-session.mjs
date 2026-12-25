/**
 * For tests and scripts that call the host's /api routes without a browser: importing this gives `fetch` what a browser does for the app's
 * page. It asks /api/session once for each host and sends the cookie along; after a restart of the host it asks again.
 */
const plain = globalThis.fetch;
const cookies = new Map();
const LOCAL = /^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/;

async function cookieOf(origin) {
  const response = await plain(`${origin}/api/session`);
  await response.arrayBuffer();
  const cookie = response.headers.getSetCookie().map(x => x.split(';')[0]).find(x => x.startsWith('strata_host_')) ?? null;
  if (cookie) cookies.set(origin, cookie);
  return cookie;
}

globalThis.fetch = async (input, init = {}) => {
  const url = typeof input === 'string' || input instanceof URL ? new URL(input) : null;
  if (!url || !LOCAL.test(url.origin) || !url.pathname.startsWith('/api/') || url.pathname === '/api/health') return plain(input, init);
  const send = cookie => { const headers = new Headers(init.headers); if (cookie) headers.set('cookie', cookie); return plain(input, { ...init, headers }); };
  const response = await send(cookies.get(url.origin) ?? await cookieOf(url.origin));
  if (response.status !== 403 || !response.headers.has('x-strata-session')) return response;
  await response.arrayBuffer();
  return send(await cookieOf(url.origin));
};
