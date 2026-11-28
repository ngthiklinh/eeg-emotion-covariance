"""Stimulus gap and retention under a chosen metric, for both representations.

Post hoc check, 2026-11-27, not part of any amendment. The paper's gap is read
on window accuracy (``read_gap.py``). Test clips differ in length, so the two
matched cells weight the classes differently, and a model biased towards some
classes can show a gap that comes from that weighting alone (CLISA's negative
gap on SEED-VII). This reader repeats the gap and retention with each class
weighted equally (``--metric balanced``) and, as a check that nothing else
changed, with window accuracy, which must reproduce ``read_gap.py``.

Same rules as ``read_gap.py``: rounds complete for both cells in BOTH
directories, seeds and rounds averaged within a subject, paired over subjects,
retention floor at chance.

    python scripts/read_gap_metric.py DE_DIR COV_DIR --n-classes 7 --metric balanced
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_gap import complete_rounds, load, retention  # noqa: E402
from seedvii.metrics import metric_value  # noqa: E402
from seedvii.stats import bootstrap_ci, paired_test  # noqa: E402


def cells(rows, rounds, metric):
    """Per subject mean of ``metric`` in S3p and in S4 over the given rounds."""
    out = {}
    for cell in ("S3p", "S4"):
        bag = {}
        for r in rows:
            if r["cell"] == cell and r["round"] in rounds:
                bag.setdefault(r["test_subject"], []).append(metric_value(r, metric))
        out[cell] = {s: float(np.mean(v)) for s, v in bag.items()}
    return out["S3p"], out["S4"]


def paired(x, y):
    d = [a - b for a, b in zip(x, y)]
    lo, hi = bootstrap_ci(d)
    return {"mean": 100 * float(np.mean(d)), "ci": (100 * lo, 100 * hi),
            "p": paired_test(x, y)["p"]}


def read(de_dir, cov_dir, n_classes, metric):
    floor = 1.0 / n_classes
    rd, rc = load(de_dir), load(cov_dir)
    rounds = sorted(set(complete_rounds(rd)[0]) & set(complete_rounds(rc)[0]))
    res = {"metric": metric, "rounds": rounds}
    gaps, rhos = {}, {}
    for name, rows in (("de", rd), ("cov", rc)):
        seen, unseen = cells(rows, rounds, metric)
        subj = sorted(set(seen) & set(unseen))
        res[name] = {"seen": 100 * np.mean([seen[s] for s in subj]),
                     "unseen": 100 * np.mean([unseen[s] for s in subj]),
                     "gap": paired([seen[s] for s in subj], [unseen[s] for s in subj]),
                     "n": len(subj)}
        gaps[name] = {s: seen[s] - unseen[s] for s in subj}
        rho, dropped = retention(seen, unseen, floor)
        rhos[name] = rho
        res[name]["retention"] = 100 * float(np.mean(list(rho.values()))) if rho else None
        res[name]["dropped"] = len(dropped)
    common = sorted(set(gaps["de"]) & set(gaps["cov"]))
    res["gap_cov_minus_de"] = paired([gaps["cov"][s] for s in common],
                                     [gaps["de"][s] for s in common])
    shared = sorted(set(rhos["de"]) & set(rhos["cov"]))
    if len(shared) >= 6:
        res["retention_cov_minus_de"] = paired([rhos["cov"][s] for s in shared],
                                               [rhos["de"][s] for s in shared])
        res["retention_n"] = len(shared)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("de_dir")
    ap.add_argument("cov_dir")
    ap.add_argument("--n-classes", type=int, required=True)
    ap.add_argument("--metric", default="balanced", choices=["accuracy", "balanced"])
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    res = read(a.de_dir, a.cov_dir, a.n_classes, a.metric)
    for name in ("de", "cov"):
        r = res[name]
        g = r["gap"]
        print(f"{name:4s} seen {r['seen']:6.2f}  unseen {r['unseen']:6.2f}  gap {g['mean']:+6.2f} "
              f"[{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}] p={g['p']:.4f}  "
              f"retention {r['retention']:.2f} % (n={r['n']}, {r['dropped']} below floor)")
    g = res["gap_cov_minus_de"]
    print(f"gap cov - de  {g['mean']:+6.2f} [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}] p={g['p']:.4f}")
    if "retention_cov_minus_de" in res:
        g = res["retention_cov_minus_de"]
        print(f"retention cov - de  {g['mean']:+6.2f} [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}] "
              f"p={g['p']:.4f} (n={res['retention_n']})")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
