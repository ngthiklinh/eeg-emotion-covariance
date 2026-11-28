"""Which harness is actually installed.

Twice now a run has been read against the wrong code: once when a tarball
never transferred and every job errored, and once when re-running an older
extract command from terminal scrollback silently reverted scripts/ to a
previous version.  Both times the mistake was invisible until a number looked
wrong -- which is the worst possible moment to discover it.

So the version is written into the package at build time, printed by every
reader, and recorded in every result row.  A row can then always be traced to
the code that produced it.
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = (
    os.path.join(_HERE, "VERSION"),                                  # installed
    os.path.join(os.path.dirname(os.path.dirname(_HERE)), "VERSION"),  # repo root
)


def harness_version() -> str:
    """The build stamp, or 'unknown' when the package was not built by make_release."""
    for path in _CANDIDATES:
        try:
            with open(path) as fh:
                stamp = fh.read().strip()
            if stamp:
                return stamp
        except OSError:
            continue
    return "unknown"
