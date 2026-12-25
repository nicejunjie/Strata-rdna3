/** Who may use the host's own routes: not another site, not a page behind a name that was pointed at this computer, not a request without the page's cookie. */
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { createServer } from 'node:net';
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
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
    assert.equal((await ask(port, '/api/control/status')).status, 200);
    assert.equal((await ask(port, '/api/control/ui', { method: 'POST', headers: { 'x-strata-shutdown': secret }, body: '{}' })).status, 200);
    assert.equal((await ask(port, '/api/control/ui', { method: 'POST', body: '{}' })).status, 403);
  } finally { host.kill(); await rm(home, { recursive: true, force: true }); }
});
