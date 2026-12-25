const BASE = (globalThis as { __STRATA_HOST__?: string }).__STRATA_HOST__ ?? '';

/** Ask the host for this page's cookie again (it is good for one run of the host; index.html brings the first one). */
export const renewSession = (): Promise<void> => fetch(`${BASE}/api/session`).then(() => {}, () => {});

/** fetch for the host's own routes: when the host was restarted under an open page it says so, and the request is sent once more with the new cookie. */
export async function hostFetch(url: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(url, init);
  if (res.status !== 403 || !res.headers?.has('x-strata-session')) return res;
  await renewSession();
  return fetch(url, init);
}
