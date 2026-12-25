"""Where this Strata's own releases come from: one file (release_source.json) for every part that updates something.

This fork publishes no release files.  Upstream does, and its engine has none of this fork's work in it, so upstream's releases
are never taken by themselves: an update without a source of its own is refused with NO_RELEASES, which says how to get this
project's newest version and how to name another source on purpose (`--feed`, or STRATA_UPDATE_FEED)."""

from __future__ import annotations

import json
import os
from pathlib import Path

SOURCE = json.loads((Path(__file__).resolve().parent / "release_source.json").read_text(encoding="utf-8"))
FEED_NAME = "strata-feed.json"

#: Upstream's own addresses: only to recognise what came from there. Nothing is fetched from them unless a person names the address.
UPSTREAM = SOURCE["upstream"]["project"]
UPSTREAM_FEED = f"{SOURCE['upstream']['release_folder']}/{FEED_NAME}"
#: This project is for AMD cards: what a computer with only an NVIDIA card is told (setup, strata launch, the app, the compose files).
NO_NVIDIA = SOURCE["no_nvidia"]
#: AMD on Windows: setup compiles for AMD on Linux only, and nothing ready-made exists.
NO_WINDOWS_ENGINE = (f"{SOURCE['project']} has no ready-made engine for Windows yet, so nothing was installed or downloaded. You can build one on this "
                     "PC with tools\\hip\\build_windows.bat and then run START-HERE.bat --prebuilt <its dist folder> (docs/AMD_HIP.md). "
                     "Linux is the system this project is tested on; there setup compiles the engine by itself.")
#: Where a person reports a problem with this Strata.
ISSUES = SOURCE["issues"]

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


def feed_named() -> bool:
    """Has this project a feed of its own, or did the person name one (STRATA_UPDATE_FEED)?"""
    return bool(feed() or os.environ.get("STRATA_UPDATE_FEED"))


def from_upstream(meta: dict) -> bool:
    """Is the installed engine with this BUILD.json the original project's build?  setup.py writes where a ready-made engine came from
    ("from"); one without it was installed when upstream's address was still the default.  This project's own builds name it."""
    if meta.get("source") != "prebuilt" or meta.get("project") == SOURCE["project"]:
        return False
    return UPSTREAM.lower() in str(meta.get("from") or UPSTREAM).lower()


def usable_memory(source: str | None) -> str | None:
    """A feed an earlier update remembered.  Upstream's does not count: older versions used it without being asked."""
    if source and source.rstrip("/") in (UPSTREAM_FEED, SOURCE["upstream"]["release_folder"]) and feed() != UPSTREAM_FEED:
        return None
    return source or None
