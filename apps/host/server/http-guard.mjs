/**
 * What every listener of the host needs so that no single request can end the process.
 *
 * Node calls a request handler and forgets it: a throw in an async handler is an unhandled rejection, and an 'error' event of a file stream
 * nobody listens to is an uncaught exception. Either one ends the host, and with it every running answer.
 */
import { createReadStream } from 'node:fs';

/**
 * The address of a request, or null when it is not one this host can serve ("//", "http://[", an authority alone).
 * The base is fixed: a Host header is input too, and a strange one must not make the parse fail.
 */
export function requestUrl(req) {
  const raw = req.url ?? '/';
  if (raw.startsWith('//')) return null;      // read as "//host/path": the first part of the path would be taken for a host name
  try { return new URL(raw, 'http://localhost'); } catch { return null; }
}

/** Answer in plain text, or cut the connection when the answer has already begun. Never throws. */
export function refuse(res, status, text) {
  try {
    if (res.headersSent) { res.destroy(); return; }
    res.writeHead(status, { 'content-type': 'text/plain; charset=utf-8' });
    res.end(text);
  } catch { try { res.destroy(); } catch { /* already gone */ } }
}

/** A request listener that parses the address, answers 400 when it cannot, and turns whatever `handler(req, res, url)` lets through into a 500. */
export function guarded(handler, { log = err => console.error('[strata]', err) } = {}) {
  return async (req, res) => {
    try {
      const url = requestUrl(req);
      if (!url) return refuse(res, 400, 'Bad request');
      await handler(req, res, url);
    } catch (err) {
      try { log(err); } catch { /* the log is not worth the process */ }
      refuse(res, 500, 'Request failed');
    }
  };
}

/** Send a file (or a part of it). The file can go away between the check and the read: that ends this answer, not the host. */
export function streamFile(res, path, options) {
  const stream = createReadStream(path, options);
  stream.on('error', err => { console.error(`[strata] a file could not be sent (${err.code ?? 'error'})`); refuse(res, 500, 'Request failed'); });
  res.on('close', () => stream.destroy());
  stream.pipe(res);
}

/** The last net: something outside a request handler (a timer, an event of a socket) failed. It is logged, and the host goes on. */
export function keepRunning(target = process, log = console.error) {
  target.on('uncaughtException', err => log('[strata] unexpected error, the host goes on:', err));
  target.on('unhandledRejection', err => log('[strata] unexpected error, the host goes on:', err));
}
