"""Amendment A8 (docs/port/PREREG.md): read one row against its reference.

g = covariance - DE in the row, and dg = g(row) - g(reference), both paired over
the row's subjects; established when the bootstrap CI excludes 0 AND Wilcoxon
p < 0.05. Accuracy is window accuracy in cell S3, seeds averaged within a
subject, at one configuration (each directory must hold only that one, or
``--hp`` picks it from the reference's grid).

    python scripts/read_a8.py ROW_DE ROW_COV REF_DE REF_COV --hp 64,3e-05,0.0001 \
        [--upper 4.22 | --lower 12.27]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))
from seedvii.stats import bootstrap_ci, paired_test  # noqa: E402


def hp_key(row):
    h = row.get("hp") or {}
    return (int(h.get("embed_dim", 0)), float(h.get("lr", 0)), float(h.get("weight_decay", 0)))


def per_subject(d, hp=None):
    """{subject: mean S3 accuracy over seeds} at ``hp`` (or the one config present)."""
    bag, keys = {}, set()
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r or r.get("cell") != "S3":
                continue
            if hp is not None and hp_key(r) != hp:
                continue
            keys.add(hp_key(r))
            bag.setdefault(r["test_subject"], {}).setdefault(r["seed"], r["accuracy"])
    if len(keys) != 1:
        sys.exit(f"{d}: {len(keys)} configurations after filtering; expected one")
    seeds = {len(v) for v in bag.values()}
    return {s: float(np.mean(list(v.values()))) for s, v in bag.items()}, keys.pop(), seeds


def paired(x, y):
    d = [a - b for a, b in zip(x, y)]
    lo, hi = bootstrap_ci(d)
    p = paired_test(x, y)["p"]
    est = (lo > 0 or hi < 0) and p < 0.05
    return {"mean": 100 * float(np.mean(d)), "ci": [100 * lo, 100 * hi], "p": p,
            "established": bool(est), "better": int(sum(v > 0 for v in d))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("row_de")
    ap.add_argument("row_cov")
    ap.add_argument("ref_de")
    ap.add_argument("ref_cov")
    ap.add_argument("--hp", required=True, help="embed_dim,lr,weight_decay")
    ap.add_argument("--upper", type=float, default=None,
                    help="SEED-VII rows: g(row) <= this brings it into range")
    ap.add_argument("--lower", type=float, default=None,
                    help="sub20 rows: g(row) >= this reaches SEED-VII's size")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    e, lr, wd = a.hp.split(",")
    hp = (int(e), float(lr), float(wd))
    rd, kd, sd = per_subject(a.row_de, hp)
    rc, kc, sc = per_subject(a.row_cov, hp)
    fd, _, _ = per_subject(a.ref_de, hp)
    fc, _, _ = per_subject(a.ref_cov, hp)
    subj = sorted(set(rd) & set(rc) & set(fd) & set(fc))
    g_row = [rc[s] - rd[s] for s in subj]
    g_ref = [fc[s] - fd[s] for s in subj]
    out = {
        "n": len(subj), "seeds_per_subject": sorted(sd | sc), "hp": list(hp),
        "row": {"de": 100 * np.mean([rd[s] for s in subj]),
                "cov": 100 * np.mean([rc[s] for s in subj]),
                "g": paired([rc[s] for s in subj], [rd[s] for s in subj])},
        "ref": {"de": 100 * np.mean([fd[s] for s in subj]),
                "cov": 100 * np.mean([fc[s] for s in subj]),
                "g": paired([fc[s] for s in subj], [fd[s] for s in subj])},
        "dg": paired(g_row, g_ref),
    }
    g = out["row"]["g"]["mean"]
    if a.upper is not None:
        out["verdict"] = ("reduces the gain" if out["dg"]["established"] and out["dg"]["mean"] < 0
                          else "does not reduce the gain")
        if out["verdict"] == "reduces the gain" and g <= a.upper:
            out["verdict"] += "; brings SEED-VII into the range of the other datasets"
    if a.lower is not None:
        out["verdict"] = ("raises the gain" if out["dg"]["established"] and out["dg"]["mean"] > 0
                          else "does not raise the gain")
        if out["verdict"] == "raises the gain" and g >= a.lower:
            out["verdict"] += "; reaches SEED-VII's size"
    for k in ("row", "ref"):
        r = out[k]
        print(f"{k:4s} DE {r['de']:6.2f}  cov {r['cov']:6.2f}  g {r['g']['mean']:+6.2f} "
              f"[{r['g']['ci'][0]:+.2f}, {r['g']['ci'][1]:+.2f}] p={r['g']['p']:.4f} "
              f"{'*' if r['g']['established'] else ' '} ({r['g']['better']}/{out['n']})")
    d = out["dg"]
    print(f"dg   {d['mean']:+6.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] p={d['p']:.4f} "
          f"{'*' if d['established'] else ' '}   n={out['n']} seeds={out['seeds_per_subject']}")
    if "verdict" in out:
        print("verdict:", out["verdict"])
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
