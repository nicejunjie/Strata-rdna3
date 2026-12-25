/**
 * Where this Strata's own releases come from: strata_control/release_source.json, the file Strata Control reads too. A project that
 * publishes no release files has no source; then nothing is looked up and the person is told so, in plain words.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const NONE = { project: 'Strata', releases_api: null };

/** The source beside `root` (the folder that holds strata_control); a file that is missing or broken means "no source", never another project's. */
export function releaseSource(root) {
  try {
    const found = JSON.parse(readFileSync(join(root, 'strata_control', 'release_source.json'), 'utf8'));
    return { ...NONE, ...found };
  } catch { return NONE; }
}
export const NO_RELEASES_MESSAGE = 'This version of Strata has no release files to update from. Update the source instead: run update.sh or UPDATE.bat in its folder.';
