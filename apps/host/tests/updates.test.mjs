import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { checkComponentUpdates, checkUpdates } from '../server/updates.mjs';
import { releaseSource } from '../server/release-source.mjs';
const installed = { appVersion: '0.1.0', engineVersion: 'strata-engine 0.1.0', releases: 'https://api.github.com/repos/Niko1221/Strata/releases?per_page=30' };
const response = releases => async () => ({ ok: true, json: async () => releases });
const release = (tag, extra = {}) => ({ tag_name: tag, html_url: `https://github.com/Niko1221/Strata/releases/tag/${tag}`, ...extra });

test('release checks compare stable versions and preserve installer capability truth', async () => {
  const result = await checkUpdates(installed, response([release('v0.1.0'), release('v0.2.0'), release('v0.3.0', { prerelease: true }), release('v0.4.0', { draft: true })]));
  assert.equal(result.strata.status, 'available');
  assert.equal(result.strata.latestVersion, 'v0.2.0');
  assert.equal(result.strata.canInstall, false);
  assert.equal(result.engine.status, 'unavailable');
  assert.equal(result.engine.canInstall, false);
  assert.equal((await checkUpdates(installed, response([release('v0.1.0')]))).strata.status, 'current');
});
test('a project without releases asks nobody and says how to update', async () => {
  let asked = 0;
  const source = releaseSource(fileURLToPath(new URL('../../..', import.meta.url)));
  assert.equal(source.releases_api, null);
  assert.equal(releaseSource('/nowhere').releases_api, null);
  const result = await checkUpdates({ ...installed, releases: source.releases_api }, async () => { asked++; return { ok: true, json: async () => [release('v9.0.0')] }; });
  assert.equal(asked, 0); assert.equal(result.strata.status, 'unavailable'); assert.match(result.strata.message, /update\.sh/);
  const packaged = await checkComponentUpdates({ control: { version: '0.2.3', updateCheck: async () => { throw Object.assign(new Error('Strata-rdna3 publishes no release files, so there is nothing to update from.'), { exitCode: 5 }); } } });
  for (const part of [packaged.strata, packaged.engine]) { assert.equal(part.status, 'unavailable'); assert.equal(part.canInstall, false); assert.match(part.message, /update\.sh/); }
});
test('empty, failed and unknown release checks never claim up to date', async () => {
  assert.equal((await checkUpdates(installed, response([]))).strata.status, 'no-releases');
  assert.equal((await checkUpdates(installed, async () => ({ ok: false, status: 403 }))).strata.status, 'error');
  assert.equal((await checkUpdates({ ...installed, appVersion: 'development' }, response([release('v0.2.0')]))).strata.status, 'unavailable');
  assert.equal((await checkUpdates(installed, response({ invalid: true }))).strata.status, 'error');
});
test('release content cannot inject an external or script update link', async () => {
  const result = await checkUpdates(installed, response([release('v0.2.0', { html_url: 'javascript:alert(1)' })]));
  assert.equal(result.strata.status, 'available');
  assert.equal(result.strata.releaseUrl, undefined);
});

test('offline, "Check for updates" says there is no internet connection instead of "fetch failed"', async () => {
  const offline = async () => { throw Object.assign(new TypeError('fetch failed'), { cause: Object.assign(new Error('getaddrinfo ENOTFOUND api.github.com'), { code: 'ENOTFOUND' }) }); };
  const result = await checkUpdates(installed, offline);
  assert.equal(result.strata.status, 'error');
  assert.equal(result.strata.message, "No internet connection. Try again when you're online.");
  for (const reason of ['EAI_AGAIN', 'ECONNREFUSED', 'ENETUNREACH']) {
    const r = await checkUpdates(installed, async () => { throw Object.assign(new Error('connect failed'), { code: reason }); });
    assert.equal(r.strata.message, "No internet connection. Try again when you're online.", reason);
  }
  // a slow or broken server is not "offline"
  const slow = await checkUpdates(installed, async () => { throw Object.assign(new Error('The operation was aborted due to timeout'), { name: 'TimeoutError' }); });
  assert.equal(slow.strata.message, 'The release check timed out. Try again.');
});
