/**
 * Who may use the host's own routes (/api/*).
 *
 * The host listens on this computer only, but every page open in the person's browser can send requests to this computer too. Three checks:
 *
 *   Host    the name the request was sent to must be this computer (or a name in STRATA_ALLOWED_HOSTS). A page whose own domain was pointed at
 *           127.0.0.1 ("DNS rebinding") looks like the same origin to the browser, and only this name gives it away.
 *   Origin  a page may only be the app's own page, not another site and not another program's page on another port of this computer.
 *   token   everything that is not in OPEN needs a secret made at each start. The app's page gets it as a cookie with index.html (or with
 *           GET /api/session after the host was restarted); no script can read it, and the browser does not send it for another site.
 *
 * What this does not do: a program that runs on this computer can ask for the page and take the cookie, as a browser does. The routes are
 * protected from web pages and from other computers, not from the other programs of this computer.
 *
 * Settings (environment): STRATA_ALLOWED_HOSTS  extra names, comma separated, for example the name of a proxy on your own network.
 *                         STRATA_UI_ORIGIN      where the page comes from in development (the Vite server).
 */
import { randomBytes, timingSafeEqual } from 'node:crypto';

const list = value => String(value ?? '').split(',').map(x => x.trim().toLowerCase()).filter(Boolean);
const IPV4 = /^\d{1,3}(\.\d{1,3}){3}$/;
const LOOPBACK = name => name === 'localhost' || name === '[::1]' || (IPV4.test(name) && name.startsWith('127.'));

/** The name in a Host header without its port, or null when it is not a plain name or address. */
export function hostName(value) {
  const found = /^(\[[0-9a-f:.]+\]|[a-z0-9._-]+)(?::\d{1,5})?$/i.exec(String(value ?? ''));
  return found ? found[1].toLowerCase() : null;
}

/** Routes that need no token: they change nothing and hold no file, or they check a secret of their own (the shell's, the agent's). */
const OPEN = new Set(['GET /api/health', 'HEAD /api/health', 'GET /api/session', 'GET /api/control/status',
  'POST /api/control/ui', 'POST /api/control/shutdown', 'POST /api/app/drop']);
const isOpen = (method, path) => OPEN.has(`${method} ${path}`) || path.startsWith('/api/internal/');

export function createAppSession({ port, bind = '127.0.0.1', env = process.env, token = randomBytes(32).toString('hex') } = {}) {
  const names = new Set(list(env.STRATA_ALLOWED_HOSTS).map(x => hostName(x)).filter(Boolean));
  const pages = new Set(list(env.STRATA_UI_ORIGIN ?? (env.STRATA_PACKAGED === '1' ? '' : 'http://localhost:5199,http://127.0.0.1:5199')));
  // Browsers share cookies between the ports of one address: two hosts must not overwrite each other's.
  const cookieName = `strata_host_${port}`;
  const local = name => name !== null && (LOOPBACK(name) || names.has(name));
  const same = given => { const a = Buffer.from(String(given ?? '')), b = Buffer.from(token); return a.length === b.length && timingSafeEqual(a, b); };
  const fromCookie = req => String(req.headers.cookie ?? '').split(';').map(x => x.trim()).find(x => x.startsWith(`${cookieName}=`))?.slice(cookieName.length + 1);

  /** May this Host reach the listener at all? Opened to the network on purpose (STRATA_BIND), the inference API also answers to its addresses. */
  function hostAllowed(req, path) {
    const name = hostName(req.headers.host);
    if (local(name)) return true;
    if (LOOPBACK(bind) || name === null || !path.startsWith('/v1/')) return false;
    return IPV4.test(name) || name.startsWith('[') || name === String(bind).toLowerCase();      // an address cannot be rebound, a name can
  }
  function pageAllowed(req) {
    const origin = req.headers.origin;
    if (origin !== undefined) return pages.has(String(origin).toLowerCase()) || [`http://${req.headers.host}`, `https://${req.headers.host}`].includes(origin);
    const site = req.headers['sec-fetch-site'];       // a browser says where a request without an Origin (a picture, a link) comes from
    return site === undefined || site === 'same-origin' || site === 'none';
  }
  /**
   * The inference API (/v1/*, also through sharing and the tunnel): may the page that sent this request use the model? With an API key any
   * page may ask, the key decides. Without one only this computer's own pages, a name in STRATA_ALLOWED_HOSTS, and browser extensions and
   * desktop apps (no web site can send their origins); the engine's own server has the same rule. A program sends no Origin and is not affected.
   */
  function inferenceOrigin(req, hasKey) {
    const origin = req.headers.origin;
    if (origin === undefined) return { allowed: true, cors: hasKey ? '*' : null };
    if (hasKey) return { allowed: true, cors: '*' };
    const given = String(origin).toLowerCase(), found = /^https?:\/\/(.+)$/.exec(given), name = found ? hostName(found[1]) : null;
    const allowed = pages.has(given) || /^(chrome-extension|moz-extension|safari-web-extension|app|tauri):\/\//.test(given)
      || local(name) || (name !== null && found[1] === String(req.headers.host).toLowerCase() && (IPV4.test(name) || name.startsWith('[')));
    return { allowed, cors: allowed ? origin : null };
  }
  return {
    inferenceOrigin,
    token, cookieName,
    cookie: `${cookieName}=${token}; Path=/api; HttpOnly; SameSite=Strict`,
    hostAllowed,
    /** null when an /api request may go on, else { status, message, renew }. `renew`: the app's page asks /api/session and tries again. */
    refusal(req, path, method) {
      if (!pageAllowed(req)) return { status: 403, message: 'Open the local Strata app to use host controls.' };
      if (isOpen(method, path) || same(fromCookie(req)) || same(req.headers['x-strata-token'])) return null;
      return { status: 403, message: 'Reload the Strata page to go on.', renew: true };
    },
  };
}
