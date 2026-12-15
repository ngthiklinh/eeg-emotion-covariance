"""What makes two result rows comparable, and what does not.

Three readers have now grouped rows too coarsely and silently averaged
different configurations into one number:

  * `read.py arm` mixed ``vaswani`` with ``vaswani_at`` and reported 29.72, which is
    neither of them.
  * `read.py gap` mixed 8,640 rows of per_session/paper with 789 rows of
    per_subject/repo left over from an aborted run, in the project's headline
    result.
  * `read.py arm` would have mixed ``--fusion-readout cls`` with ``pooled`` -- the
    two arms of the fusion experiment -- because both are method ``maet``.

The key is derived from ``job_id`` rather than from a hand-written field list.
The runner already guarantees that two jobs differing in ANY configuration flag
get different job_ids; that is the id's entire purpose. A key derived from it
cannot fall behind when a new flag is added, whereas every explicit field list
in this project has fallen behind at least once.

    job_id = cell | seed | fold | method | hp | normalizer | modality | flags...

``cell``, ``seed`` and ``hp`` are deliberately excluded: readers select the cell
themselves, and averaging over the hyper-parameter grid and over seeds is the
reporting protocol, not an accident.
"""

_FALLBACK_DEFAULTS = (
    ("method", None), ("normalizer", "?"), ("modality", "?"),
    ("eye_dims", "all"), ("maet_semantics", "repo"),
    ("fusion_readout", "cls"), ("domain_readout", "cls"),
    ("fusion_norm", False), ("aux_loss_weight", 0.0),
    ("tta", "none"), ("phases", 1), ("prompt", False),
)


def arm_key(row):
    """A hashable identity for the configuration that produced ``row``."""
    jid = row.get("job_id")
    if jid:
        p = jid.split("|")
        if len(p) >= 7:
            return (p[3], p[5], p[6]) + tuple(p[7:])
    # Rows written before job_id was recorded, and synthetic rows in tests.
    return tuple(row.get(name, default) for name, default in _FALLBACK_DEFAULTS)


def arm_label(key):
    """A one-line human name for an arm key."""
    return " / ".join(str(k) for k in key if k not in (None, "", False, 0.0, "all",
                                                       "repo", "cls", "none", 1))


def arm_diff(key_a, key_b):
    """Human-readable list of what differs between two arm keys.

    A paired comparison is only interpretable when the arms differ in ONE
    thing. `read.py arm` reported "ESTABLISHED: the arm helps" for +2.88 pp between
    an EEG-only maet/paper arm and a multimodal maet_at/repo arm -- three
    differences at once -- and the gain was attributed to adding eye data.
    """
    out = []
    for i, name in enumerate(("method", "normalizer", "modality")):
        a = key_a[i] if i < len(key_a) else None
        b = key_b[i] if i < len(key_b) else None
        if a != b:
            out.append(f"{name} ({a} -> {b})")
    # Suffixes carry a letter code and a value ("me15", "fde800", "w3"), so a
    # plain set difference counts ONE dimension changing value as TWO changes.
    # That mislabelled the cleanest comparison in the project -- de256 against
    # de800, identical but for the transform length -- as CONFOUNDED, which
    # would have made a real result unquotable. Group by the letter code first.
    fa, fb = _by_code(key_a[3:]), _by_code(key_b[3:])
    for code in sorted(set(fa) & set(fb)):
        if fa[code] != fb[code]:
            out.append(f"{code} ({fa[code]} -> {fb[code]})")
    for code in sorted(set(fa) - set(fb)):
        out.append(f"-{code}{fa[code]}")
    for code in sorted(set(fb) - set(fa)):
        out.append(f"+{code}{fb[code]}")
    return out


#: Every suffix code ``runner.Job.id`` emits. Checked against a real Job in
#: tests/test_read_arm.py, so a new suffix cannot be left out silently.
SUFFIX_CODES = ("v", "e", "p", "prompt", "d", "l", "w", "s", "fr", "dr", "fn",
                "fm", "mi", "me", "se", "f", "em", "sp", "ta", "a", "md", "t",
                "gc", "ms", "dt", "wd", "lw", "mx", "in", "cd", "kd", "kc", "sd",
                "al", "ds")


def _by_code(flags):
    """``("me15", "fde800", "emgate")`` -> ``{"me": "15", "f": "de800", "em": "gate"}``.

    The code is the longest entry of SUFFIX_CODES the flag starts with. Taking
    the leading run of letters instead read an all-letter value as part of the
    code: ``emlate`` against ``emgate`` -- the eye-gate experiment, one flag
    changing value -- came out as two different codes and printed CONFOUNDED
    over the one comparison built to be causal. A flag matching no known code
    still falls back to its leading letters, so it is never dropped.

    arm_key's fallback path returns typed field values rather than job_id
    suffixes, and those are positional: two different fields can both be False,
    and keying them by value would silently merge them. Anything that is not a
    suffix string is keyed by its position instead.
    """
    out = {}
    for pos, f in enumerate(flags):
        if isinstance(f, str):
            known = [c for c in SUFFIX_CODES if f.startswith(c)]
            if known:
                code = max(known, key=len)
            else:
                i = 0
                while i < len(f) and f[i].isalpha():
                    i += 1
                code = f[:i]
            out[code] = f[len(code):]
        else:
            out[f"#{pos}"] = str(f)
    return out
