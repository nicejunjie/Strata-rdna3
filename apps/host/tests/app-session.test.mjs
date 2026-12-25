/** Who may use the host's own routes: not another site, not a page behind a name that was pointed at this computer, not a request without the page's cookie. */
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { createServer } from 'node:net';
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAppSession, hostName } from '../server/app-session.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const delay = ms => new Promise(r => setTimeout(r, ms));
async function freePort() { const s = createServer(); await new Promise(r => s.listen(0, '127.0.0.1', r)); const p = s.address().port; await new Promise(r => s.close(r)); return p; }
/** node:http, because fetch does not let the Host header be chosen. */
const ask = (port, path, { method = 'GET', headers = {}, body } = {}) => new Promise((resolve, reject) => {
  const r = http.request({ host: '127.0.0.1', port, path, method, headers: { host: `127.0.0.1:${port}`, ...headers } }, res => { let text = ''; res.on('data', d => text += d); res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, text })); });
  r.on('error', reject); r.end(body);
});

test('names in a Host header', () => {
  assert.equal(hostName('127.0.0.1:8791'), '127.0.0.1'); assert.equal(hostName('LOCALHOST'), 'localhost'); assert.equal(hostName('[::1]:80'), '[::1]');
  for (const bad of ['', undefined, 'a b', 'x@127.0.0.1', '127.0.0.1:80:80', '127.0.0.1/']) assert.equal(hostName(bad), null, String(bad));
});

test('which hosts the listener answers', () => {
  const ok = (session, host, path = '/api/native') => session.hostAllowed({ headers: { host } }, path);
  const plain = createAppSession({ port: 1, env: {} });
  for (const h of ['127.0.0.1:1', 'localhost:9', '[::1]:1', '127.9.9.9']) assert.ok(ok(plain, h), h);
  for (const h of ['evil.example', '127.0.0.1.evil.example', '192.168.1.5:1', 'localhost.evil.example', undefined]) { assert.ok(!ok(plain, h), String(h)); assert.ok(!ok(plain, h, '/v1/models'), String(h)); assert.ok(!ok(plain, h, '/'), String(h)); }
  assert.ok(ok(createAppSession({ port: 1, env: { STRATA_ALLOWED_HOSTS: 'box.lan, other' } }), 'box.lan:1'));
  const open = createAppSession({ port: 1, bind: '0.0.0.0', env: {} });       // opened on purpose: inference by address, never the host's own routes
  assert.ok(ok(open, '192.168.1.5:1', '/v1/models')); assert.ok(!ok(open, '192.168.1.5:1')); assert.ok(!ok(open, 'evil.example', '/v1/models'));
});

test('which pages may use the inference API', () => {
  const s = createAppSession({ port: 1, env: { STRATA_ALLOWED_HOSTS: 'box.lan' } });
  const may = (origin, key = false, host = '127.0.0.1:1') => s.inferenceOrigin({ headers: { host, ...(origin === undefined ? {} : { origin }) } }, key);
  for (const o of [undefined, 'http://127.0.0.1:1', 'http://localhost:3000', 'https://box.lan', 'chrome-extension://abc', 'tauri://localhost']) assert.ok(may(o).allowed, String(o));
  assert.ok(may('http://192.168.1.5:8792', false, '192.168.1.5:8792').allowed, 'its own page through sharing');
  for (const o of ['https://example.com', 'null', 'https://localhost.example.com', 'http://192.168.1.9', 'nonsense']) { assert.deepEqual(may(o), { allowed: false, cors: null }, o); assert.deepEqual(may(o, true), { allowed: true, cors: '*' }, o); }
  assert.ok(!may('http://evil.example:8792', false, 'evil.example:8792').allowed, 'a name that was pointed at this computer');
});

test('the running host: Host, Origin and cookie; the page gets the cookie and works with it', { timeout: 40000 }, async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-session-')), port = await freePort(), dist = join(home, 'dist');
  await mkdir(dist); await writeFile(join(dist, 'index.html'), '<title>Strata</title>');
  const secret = 's'.repeat(64);
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, stdio: 'ignore', env: { ...process.env, STRATA_HOME: home, STRATA_DIST: dist, STRATA_MODELS_DIR: join(home, 'models'), STRATA_PORT: String(port), STRATA_SHARE_PORT: String(await freePort()), STRATA_TUNNEL_PORT: String(await freePort()), STRATA_REAL_ENGINE: '0', STRATA_SHUTDOWN_TOKEN: secret, STRATA_UI_MODE: 'window' } });
  try {
    let up = false;
    for (let i = 0; i < 150 && !up; i++) { try { up = (await ask(port, '/api/health')).status === 200; } catch { await delay(100); } }
    assert.ok(up);
    // without the cookie: what changes something, what reads a file, what lists the person's things
    for (const [path, method] of [['/api/engine/stop', 'POST'], ['/api/tasks', 'POST'], ['/api/files/raw?sessionId=x&path=a.png', 'GET'], ['/api/local-models/browse?directory=/', 'GET'], ['/api/serving', 'GET'], ['/api/events', 'GET']]) {
      const r = await ask(port, path, { method }); assert.equal(r.status, 403, path); assert.equal(r.headers['x-strata-session'], 'renew');
      assert.equal(r.headers['access-control-allow-origin'], undefined);
    }
    const page = await ask(port, '/');
    const cookie = page.headers['set-cookie'][0].split(';')[0];
    assert.match(page.headers['set-cookie'][0], /; Path=\/api; HttpOnly; SameSite=Strict$/);
    assert.equal((await ask(port, '/api/session')).headers['set-cookie'][0].split(';')[0], cookie);
    const origin = `http://127.0.0.1:${port}`;
    assert.equal((await ask(port, '/api/serving', { headers: { cookie } })).status, 200);
    assert.equal((await ask(port, '/api/engine/stop', { method: 'POST', headers: { cookie, origin } })).status, 200);
    assert.equal((await ask(port, '/api/serving', { headers: { cookie, origin: 'http://localhost:5199' } })).status, 200, 'the development page');
    // even with the cookie: another site, another port of this computer, an opaque page, a name that points here
    for (const other of ['https://example.com', 'http://127.0.0.1:1', 'null', 'nonsense']) assert.equal((await ask(port, '/api/serving', { headers: { cookie, origin: other } })).status, 403, other);
    for (const site of ['cross-site', 'same-site']) assert.equal((await ask(port, '/api/serving', { headers: { cookie, 'sec-fetch-site': site } })).status, 403, site);
    for (const path of ['/', '/api/health', '/api/session', '/api/serving', '/v1/models']) assert.equal((await ask(port, path, { headers: { cookie, host: `evil.example:${port}`, origin: `http://evil.example:${port}` } })).status, 403, path);
    assert.equal((await ask(port, '/api/serving', { headers: { cookie: cookie.replace(/.$/, c => c === '0' ? '1' : '0') } })).status, 403);
    // the inference API and the shell need no cookie
    assert.equal((await ask(port, '/v1/models')).status, 200);
    // a page of another site may use the model only with a key: the request is refused, not just its answer hidden
    const plainPost = { method: 'POST', headers: { origin: 'https://example.com', 'content-type': 'text/plain' }, body: '{"messages":[]}' };
    const refused = await ask(port, '/v1/chat/completions', plainPost);
    assert.equal(refused.status, 403); assert.equal(refused.headers['access-control-allow-origin'], undefined);
    assert.equal((await ask(port, '/v1/chat/completions', { method: 'OPTIONS', headers: { origin: 'https://example.com' } })).status, 403);
    assert.equal((await ask(port, '/v1/models', { headers: { origin: 'http://localhost:3000' } })).headers['access-control-allow-origin'], 'http://localhost:3000');
    assert.equal((await ask(port, '/api/serving', { method: 'PATCH', headers: { cookie, 'content-type': 'application/json' }, body: '{"apiKey":"k-1"}' })).status, 200);
    assert.equal((await ask(port, '/v1/models', { headers: { origin: 'https://example.com' } })).status, 401);
    const withKey = await ask(port, '/v1/models', { headers: { origin: 'https://example.com', authorization: 'Bearer k-1' } });
    assert.equal(withKey.status, 200); assert.equal(withKey.headers['access-control-allow-origin'], '*');
    if (process.platform !== 'win32') assert.equal((await stat(join(home, 'data', 'state.json'))).mode & 0o077, 0, 'the key is for this user only');
    assert.equal((await ask(port, '/api/control/status')).status, 200);
    assert.equal((await ask(port, '/api/control/ui', { method: 'POST', headers: { 'x-strata-shutdown': secret }, body: '{}' })).status, 200);
    assert.equal((await ask(port, '/api/control/ui', { method: 'POST', body: '{}' })).status, 403);
  } finally { host.kill(); await rm(home, { recursive: true, force: true }); }
});
