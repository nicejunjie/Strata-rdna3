/** No single request may end the host, on its own port or on the shared one. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { connect, createServer } from 'node:net';
import { spawn } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createLocalShare } from '../server/local-share.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const delay = ms => new Promise(r => setTimeout(r, ms));
async function freePort() { const s = createServer(); await new Promise(r => s.listen(0, '127.0.0.1', r)); const p = s.address().port; await new Promise(r => s.close(r)); return p; }
/** The status line for a request target sent exactly as written (fetch would tidy it up). */
const raw = (port, target, headers = 'Host: 127.0.0.1\r\n') => new Promise((resolve, reject) => {
  const socket = connect(port, '127.0.0.1', () => socket.write(`GET ${target} HTTP/1.1\r\n${headers}Connection: close\r\n\r\n`));
  let text = ''; socket.on('data', d => text += d); socket.on('error', reject); socket.on('close', () => resolve(Number(text.split(' ')[1])));
});
const BAD = ['//', '///', 'http://[', '//[::1'];

test('the shared listener answers 400 to an address it cannot read, and a failing handler 500; it goes on after both', async () => {
  const died = []; const note = e => died.push(e);
  process.on('unhandledRejection', note);
  const share = createLocalShare({ host: '127.0.0.1', port: 0, hasKey: () => true, handle: async (req, res) => {
    if (req.headers['x-late']) { res.writeHead(200); res.write('x'); }
    if (req.headers['x-fail'] || req.headers['x-late']) throw new Error('boom');
    res.writeHead(200); res.end('ok');
  } });
  const port = Number(new URL((await share.start()).url).port);
  try {
    for (const target of BAD) assert.equal(await raw(port, target), 400, target);
    assert.equal(await raw(port, '/v1/models', 'Host: x\r\nx-fail: 1\r\n'), 500);
    assert.equal(await raw(port, '/v1/models', 'Host: x\r\nx-late: 1\r\n'), 200);
    assert.equal(await raw(port, '/v1/models'), 200);
    await delay(20); assert.deepEqual(died, []);
  } finally { process.off('unhandledRejection', note); await share.stop(); }
});

test('the host answers 400 to an address it cannot read and goes on', { timeout: 40000 }, async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-guard-')), port = await freePort();
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, stdio: 'ignore', env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_PORT: String(port), STRATA_SHARE_PORT: String(await freePort()), STRATA_TUNNEL_PORT: String(await freePort()), STRATA_REAL_ENGINE: '0' } });
  let ended = null; host.on('exit', code => { ended = code ?? 'signal'; });
  try {
    let up = false;
    for (let i = 0; i < 150 && !up; i++) { try { up = (await fetch(`http://127.0.0.1:${port}/api/health`)).ok; } catch { await delay(100); } }
    assert.ok(up, 'the host answers');
    for (const target of BAD) assert.equal(await raw(port, target), 400, target);
    await raw(port, '/api/health', 'Host: a b[\r\n');       // any answer will do
    await delay(100);
    assert.equal(ended, null, 'the host is still running');
    assert.equal(await raw(port, '/api/health'), 200);
  } finally { host.kill(); await rm(home, { recursive: true, force: true }); }
});
