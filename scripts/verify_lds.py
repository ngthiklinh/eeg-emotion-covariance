"""Can we reproduce the released de_LDS from the released de?  No GPU.

The window-length arm measured +4.95 pp on UNSMOOTHED features, where the
baseline is 22.15%.  Every other number in this project sits on ``de_LDS``,
where the baseline is 31.08%.  So the smoothing step is worth about 9 points on
its own, and until we own it the +4.95 cannot be carried into the pipeline the
paper's 40.69% lives in.

The released file carries both arrays, so this needs no raw signal and no
guessed parameters: run a candidate smoother on ``de_`` and compare against
``de_LDS_``.

The paper cites the linear dynamical system of Shi & Lu.  With A = C = 1 that is
a random-walk Kalman filter followed by an RTS backward pass, and its behaviour
depends on ONE number -- the ratio of process to observation noise.  Scaling both
noises together leaves the gain unchanged, so scanning that ratio scans the whole
family rather than a slice of it.
"""
import argparse
import math
import os
import sys

import numpy as np
import scipy.io

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from verify_de import _r  # noqa: E402


def lds_smooth(z, q, v0=None, predict_first=True):
    """RTS-smooth ``z`` of shape ``(T, D)`` along time, one random walk per column.

    ``q`` is the process-to-observation noise ratio (observation noise fixed at
    1, which costs no generality: only the ratio sets the Kalman gain).
    ``v0`` defaults to each column's own variance, which is what an LDS fitted
    per series would start from.

    ``predict_first`` is an initialisation detail worth a flag rather than a
    guess: whether the prior is advanced by one process step before the first
    observation is absorbed.  It changes only the head of each series, which is
    exactly the shape of a small, stubborn residual -- and a clip here can be
    as short as 13 windows, so the head is a real fraction of it.
    """
    z = np.asarray(z, float)
    if z.ndim == 1:
        z = z[:, None]
    n, d = z.shape
    if n == 0:
        return z
    v0 = z.var(axis=0) if v0 is None else np.full(d, float(v0))

    xf = np.empty((n, d))          # filtered mean
    pf = np.empty((n, d))          # filtered variance
    pp = np.empty((n, d))          # one-step predicted variance

    x, p = z.mean(axis=0), v0      # the series mean is the LDS's u0
    for t in range(n):
        p_pred = p + q if (t or predict_first) else p
        pp[t] = p_pred
        k = p_pred / (p_pred + 1.0)
        x = x + k * (z[t] - x)
        p = (1.0 - k) * p_pred
        xf[t], pf[t] = x, p

    xs, ps = xf.copy(), pf.copy()
    for t in range(n - 2, -1, -1):
        j = pf[t] / pp[t + 1]
        xs[t] = xf[t] + j * (xs[t + 1] - xf[t])
        ps[t] = pf[t] + j * j * (ps[t + 1] - pp[t + 1])
    return xs


def refine(de, de_lds, q, v0s, top):
    """Once the noise ratio is pinned, the residual can only be initialisation.

    Reported as a table rather than silently taking the best, so a variant that
    wins by a hair is visible as such.
    """
    rows = []
    for v0 in v0s:
        for pf in (True, False):
            got = lds_smooth(de, q, None if v0 is None else v0, pf)
            r, slope, off = _r(de_lds, got)
            label = "var(series)" if v0 is None else f"{v0:g}"
            rows.append((r, float(np.abs(de_lds - got).max()), label, pf, slope, off))
    rows.sort(reverse=True)
    return rows[:top]


def scan(de, de_lds, ratios):
    """Best agreement over the noise-ratio family, and the runner-up, so a flat
    optimum is visible rather than reported as a discovery."""
    rows = []
    for q in ratios:
        got = lds_smooth(de, q)
        r, slope, off = _r(de_lds, got)
        rows.append((r, float(np.abs(de_lds - got).max()), q, slope, off))
    rows.sort(reverse=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--subject", default="1")
    ap.add_argument("--clips", type=int, default=3)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--refine", type=float, default=None,
                    help="fix the noise ratio at this value and scan the "
                         "initialisation instead, e.g. --refine 1e-3")
    args = ap.parse_args(argv)

    feat = scipy.io.loadmat(os.path.join(args.data_dir, "EEG_Features",
                                         f"{args.subject}.mat"))
    ratios = [10.0 ** e for e in np.arange(-6.0, 2.01, 0.25)]
    print(f"subject {args.subject}   scanning {len(ratios)} noise ratios "
          f"from {ratios[0]:.0e} to {ratios[-1]:.0e}")

    for c in range(1, args.clips + 1):
        de, lds = feat.get(f"de_{c}"), feat.get(f"de_LDS_{c}")
        if de is None or lds is None:
            print(f"  clip {c}: missing de_ or de_LDS_")
            continue
        t = de.shape[0]
        flat_de = de.reshape(t, -1)
        flat_lds = lds.reshape(t, -1)
        base_r, _, _ = _r(flat_lds, flat_de)
        print(f"\n  clip {c}: {t} windows, {flat_de.shape[1]} series")
        print(f"    no smoothing at all:      r={base_r:+.6f}  "
              f"max|diff|={np.abs(flat_lds - flat_de).max():.4f}")
        if args.refine is None:
            for r, md, q, slope, off in scan(flat_de, flat_lds, ratios)[:args.top]:
                print(f"    q={q:9.3e}  r={r:+.6f}  max|diff|={md:.4f}  "
                      f"fit: a = {slope:.4f}*b + {off:+.4f}")
            continue
        v0s = [None, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        print(f"    q fixed at {args.refine:g}; scanning V0 and the first step")
        for r, md, v0, pf, slope, off in refine(flat_de, flat_lds, args.refine,
                                                v0s, args.top):
            print(f"    V0={v0:>11s}  predict_first={str(pf):5s}  r={r:+.8f}  "
                  f"max|diff|={md:.5f}  fit: a = {slope:.4f}*b + {off:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
