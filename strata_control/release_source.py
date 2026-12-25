"""Where this Strata's own releases come from: one file (release_source.json) for every part that updates something.

This fork publishes no release files.  Upstream does, and its engine has none of this fork's work in it, so upstream's releases
are never taken by themselves: an update without a source of its own is refused with NO_RELEASES, which says how to get this
project's newest version and how to name another source on purpose (`--feed`, or STRATA_UPDATE_FEED)."""

from __future__ import annotations

import json
from pathlib import Path

SOURCE = json.loads((Path(__file__).resolve().parent / "release_source.json").read_text(encoding="utf-8"))
FEED_NAME = "strata-feed.json"

#: Upstream's own addresses: for a person who asks for them, never a default.
UPSTREAM = SOURCE["upstream"]["project"]
UPSTREAM_FEED = f"{SOURCE['upstream']['release_folder']}/{FEED_NAME}"
#: Ready-made packages for other makes of graphics card (this project is for AMD cards).
PACKAGES_PAGE = SOURCE["upstream"]["packages_page"]

NO_RELEASES = (f"{SOURCE['project']} publishes no release files, so there is nothing to update from. Nothing was changed. Update the source instead "
               "(update.sh or UPDATE.bat: it fetches the newest version and compiles the engine again). To use another source on purpose, name it "
               "with --feed or STRATA_UPDATE_FEED.")


class NoReleases(RuntimeError):
    """No update source is configured and none was named."""

    def __init__(self) -> None:
        super().__init__(NO_RELEASES)


def feed() -> str | None:
    """The address of this project's signed feed, or None when it publishes none."""
    folder = SOURCE["release_folder"]
    return f"{folder.rstrip('/')}/{FEED_NAME}" if folder else None


def usable_memory(source: str | None) -> str | None:
    """A feed an earlier update remembered.  Upstream's does not count: older versions used it without being asked."""
    if source and source.rstrip("/") in (UPSTREAM_FEED, SOURCE["upstream"]["release_folder"]) and feed() != UPSTREAM_FEED:
        return None
    return source or None
