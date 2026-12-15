"""Aggregation and inference over the raw JSONL rows.

Reduction rule (spec section 6): one paired observation **per subject**, formed
by averaging over rounds, seeds and the whole hyper-parameter grid.  The grid is
averaged, never maximised -- that is what makes the harness structurally
leak-free rather than leak-free by discipline.

Primary endpoint: ``S3p - S4`` per method, paired Wilcoxon over the 20 subjects.
Sign and magnitude are both results to be measured.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import CHANCE, INV_EMOTION_MAP, N_CLASSES


# --------------------------------------------------------------------------- #
#  Loading
# --------------------------------------------------------------------------- #

def load_results(out_dir: str) -> "pd.DataFrame":
    import pandas as pd

    rows, errors = [], 0
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith(".jsonl"):
            continue
        with open(os.path.join(out_dir, fn)) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    errors += 1
                    continue
                if "error" in r:
                    errors += 1
                    continue
                rows.append(r)
    if errors:
        print(f"[stats] skipped {errors} failed/corrupt rows")
    if not rows:
        raise SystemExit(f"no usable rows in {out_dir!r}")

    df = pd.DataFrame(rows)
    df["embed_dim"] = df["hp"].map(lambda h: h.get("embed_dim"))
    df["lr"] = df["hp"].map(lambda h: h.get("lr"))
    df["weight_decay"] = df["hp"].map(lambda h: h.get("weight_decay"))
    return df


# --------------------------------------------------------------------------- #
#  Inference primitives
# --------------------------------------------------------------------------- #

def bootstrap_ci(x: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def rank_biserial(a: Sequence[float], b: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation for the Wilcoxon signed-rank test.

    r = (W+ - W-) / (W+ + W-), in [-1, 1].  Positive means ``a > b``.
    """
    from scipy.stats import rankdata

    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = rankdata(np.abs(d))
    wp, wn = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((wp - wn) / (wp + wn))


def paired_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank + effect size + bootstrap CI on the difference."""
    from scipy.stats import wilcoxon

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, "paired test needs equal-length vectors"
    d = a - b
    if np.allclose(d, 0):
        stat, p = 0.0, 1.0
    else:
        stat, p = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    lo, hi = bootstrap_ci(d)
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
            "ci_lo": lo, "ci_hi": hi, "statistic": float(stat), "p": float(p),
            "rank_biserial": rank_biserial(a, b)}


def holm_bonferroni(pvals: Sequence[float], alpha: float = 0.05) -> List[bool]:
    """Step-down Holm.  Returns a reject/accept flag per input position."""
    m = len(pvals)
    order = np.argsort(pvals)
    reject = [False] * m
    for rank, idx in enumerate(order):
        if pvals[idx] <= alpha / (m - rank):
            reject[idx] = True
        else:
            break                       # step-down stops at the first failure
    return reject


# --------------------------------------------------------------------------- #
#  Aggregation
# --------------------------------------------------------------------------- #

def per_subject(df, cell: str, method: str, metric: str = "accuracy",
                normalizer: Optional[str] = None) -> "pd.Series":
    """One value per subject: mean over rounds, seeds and the whole HP grid."""
    sub = df[(df.cell == cell) & (df.method == method)]
    if normalizer:
        sub = sub[sub.normalizer == normalizer]
    if sub.empty:
        raise KeyError(f"no rows for cell={cell} method={method} normalizer={normalizer}")
    return sub.groupby("test_subject")[metric].mean().sort_index()


def variance_sources(df, cell: str, method: str, metric: str = "accuracy") -> Dict[str, float]:
    """Spread attributable to subject / seed / hyper-parameter config, separately."""
    sub = df[(df.cell == cell) & (df.method == method)]
    return {
        "by_subject": float(sub.groupby("test_subject")[metric].mean().std()),
        "by_seed": float(sub.groupby("seed")[metric].mean().std()),
        "by_hp": float(sub.groupby(["embed_dim", "lr", "weight_decay"])[metric].mean().std()),
        "grid_min": float(sub.groupby(["embed_dim", "lr", "weight_decay"])[metric].mean().min()),
        "grid_max": float(sub.groupby(["embed_dim", "lr", "weight_decay"])[metric].mean().max()),
    }


# --------------------------------------------------------------------------- #
#  Reports
# --------------------------------------------------------------------------- #

def report_leaderboard(df, cell: str, metric: str = "accuracy") -> str:
    lines = [f"\n### {cell} leaderboard ({metric}, chance = {CHANCE*100:.2f}%)",
             "",
             "| method | verified | mean | std(subject) | 95% CI | grid min-max | n_subj |",
             "|---|---|---:|---:|---|---|---:|"]
    for method in sorted(df[df.cell == cell].method.unique()):
        s = per_subject(df, cell, method, metric)
        lo, hi = bootstrap_ci(s.values)
        v = variance_sources(df, cell, method, metric)
        ver = bool(df[(df.cell == cell) & (df.method == method)].verified.iloc[0])
        lines.append(
            f"| {method} | {'yes' if ver else '**no**'} | {s.mean()*100:.2f} | {s.std()*100:.2f} | "
            f"[{lo*100:.2f}, {hi*100:.2f}] | {v['grid_min']*100:.2f}-{v['grid_max']*100:.2f} | {len(s)} |")
    return "\n".join(lines)


def report_c0(df, cell: str = "S3", metric: str = "accuracy") -> str:
    """Claim C0 -- are any of the published cross-subject differences real?"""
    methods = sorted(df[df.cell == cell].method.unique())
    pairs, results = [], []
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            sa, sb = per_subject(df, cell, a, metric), per_subject(df, cell, b, metric)
            common = sa.index.intersection(sb.index)
            r = paired_test(sa.loc[common].values, sb.loc[common].values)
            pairs.append((a, b))
            results.append(r)
    reject = holm_bonferroni([r["p"] for r in results])

    lines = [f"\n### C0 -- paired per-subject comparisons on {cell} ({metric})",
             "",
             "Paired Wilcoxon signed-rank over subjects; Holm-Bonferroni across the family.",
             "The paper publishes no per-subject data and no test, so none of these",
             "differences has ever been checked.",
             "",
             "| A | B | mean diff (pp) | 95% CI | rank-biserial | p | Holm |",
             "|---|---|---:|---|---:|---:|:--:|"]
    for (a, b), r, rej in zip(pairs, results, reject):
        lines.append(f"| {a} | {b} | {r['mean_diff']*100:+.2f} | "
                     f"[{r['ci_lo']*100:+.2f}, {r['ci_hi']*100:+.2f}] | "
                     f"{r['rank_biserial']:+.3f} | {r['p']:.4f} | {'**yes**' if rej else 'no'} |")
    return "\n".join(lines)


def report_c1(df, metric: str = "accuracy") -> str:
    """Primary endpoint -- S3p (stimulus seen) minus S4 (stimulus unseen)."""
    methods = sorted(set(df[df.cell == "S3p"].method.unique())
                     & set(df[df.cell == "S4"].method.unique()))
    lines = ["\n### C1 -- primary endpoint: S3p - S4",
             "",
             "Train size matched (73 clips both sides), test set size matched (7 clips",
             "both sides). The single difference is whether the test clips appeared in",
             "training. **Sign and magnitude are both results.**",
             "",
             "| method | S3p | S4 | gap (pp) | 95% CI | rank-biserial | p |",
             "|---|---:|---:|---:|---|---:|---:|"]
    ps, rows = [], []
    for m in methods:
        a, b = per_subject(df, "S3p", m, metric), per_subject(df, "S4", m, metric)
        common = a.index.intersection(b.index)
        r = paired_test(a.loc[common].values, b.loc[common].values)
        ps.append(r["p"])
        rows.append((m, a.loc[common].mean(), b.loc[common].mean(), r))
    reject = holm_bonferroni(ps)
    for (m, av, bv, r), rej in zip(rows, reject):
        lines.append(f"| {m} | {av*100:.2f} | {bv*100:.2f} | {r['mean_diff']*100:+.2f} | "
                     f"[{r['ci_lo']*100:+.2f}, {r['ci_hi']*100:+.2f}] | "
                     f"{r['rank_biserial']:+.3f} | {r['p']:.4f}{' *' if rej else ''} |")
    return "\n".join(lines)


def report_axes(df, metric: str = "accuracy") -> str:
    """The 2x2, so the two generalization axes can be read off directly."""
    lines = ["\n### The 2x2 -- where generalization actually fails",
             "",
             "| method | S1 (subj seen, stim seen) | S2 (subj seen, stim unseen) | "
             "S3 (subj unseen, stim seen) | S4 (both unseen) |",
             "|---|---:|---:|---:|---:|"]
    for m in sorted(df.method.unique()):
        cells = []
        for c in ("S1", "S2", "S3", "S4"):
            try:
                cells.append(f"{per_subject(df, c, m, metric).mean()*100:.2f}")
            except KeyError:
                cells.append("-")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", f"Paper reference points: S2 = 58.11, S3 = 40.90 (MAET, EEG, accuracy). "
                  f"Chance = {CHANCE*100:.2f}."]
    return "\n".join(lines)


def report_per_emotion_gap(df, method: str = "maet_at") -> str:
    """Spec section 8.3: is any S3p-S4 gap concentrated in surprise?"""
    lines = [f"\n### Per-emotion S3p - S4 ({method})",
             "",
             "Pre-registered prediction (conditional on a non-zero overall gap):",
             "the gap concentrates in **surprise**, whose 12 clips are all magic-show",
             "videos -- the most stimulus-homogeneous class. A gap spread evenly across",
             "emotions falsifies it.",
             "",
             "| emotion | S3p | S4 | gap (pp) | p |",
             "|---|---:|---:|---:|---:|"]
    for cls in range(N_CLASSES):
        vals = {}
        for cell in ("S3p", "S4"):
            sub = df[(df.cell == cell) & (df.method == method)]
            if sub.empty:
                break
            acc = sub["per_class_acc"].map(lambda v, c=cls: v[c])
            vals[cell] = sub.assign(a=acc).groupby("test_subject")["a"].mean()
        if len(vals) != 2:
            continue
        common = vals["S3p"].index.intersection(vals["S4"].index)
        a, b = vals["S3p"].loc[common], vals["S4"].loc[common]
        ok = ~(np.isnan(a.values) | np.isnan(b.values))
        if ok.sum() < 3:
            continue
        r = paired_test(a.values[ok], b.values[ok])
        lines.append(f"| {INV_EMOTION_MAP[cls]} | {a.values[ok].mean()*100:.2f} | "
                     f"{b.values[ok].mean()*100:.2f} | {r['mean_diff']*100:+.2f} | {r['p']:.4f} |")
    return "\n".join(lines)


def report_per_clip(df, method: str = "maet_at", metric: str = "accuracy",
                    top: int = 10) -> str:
    """Which individual clips are hardest when held out -- the payoff of LOCO."""
    sub = df[(df.cell == "S4") & (df.method == method)]
    if sub.empty:
        return ""
    per_clip: Dict[int, List[float]] = {}
    for _, row in sub.iterrows():
        for cls, clip in enumerate(row["test_clips"]):
            v = row["per_class_acc"][cls]
            if not np.isnan(v):
                per_clip.setdefault(int(clip), []).append(float(v))
    items = sorted(((c, float(np.mean(v)), len(v)) for c, v in per_clip.items()),
                   key=lambda t: t[1])
    lines = [f"\n### Hardest and easiest held-out clips under S4 ({method})",
             "",
             "| rank | clip | emotion | acc when held out | n obs |",
             "|---:|---:|---|---:|---:|"]
    from .config import CLIP_LABEL
    for i, (c, v, n) in enumerate(items[:top] + items[-top:]):
        lines.append(f"| {i+1 if i < top else len(items)-2*top+i+1} | {c} | "
                     f"{INV_EMOTION_MAP[CLIP_LABEL[c]]} | {v*100:.2f} | {n} |")
    return "\n".join(lines)


def report_variance(df, cell: str = "S3", metric: str = "accuracy") -> str:
    lines = [f"\n### Variance sources on {cell} ({metric})",
             "",
             "| method | by subject | by seed | by HP config |",
             "|---|---:|---:|---:|"]
    for m in sorted(df[df.cell == cell].method.unique()):
        v = variance_sources(df, cell, m, metric)
        lines.append(f"| {m} | {v['by_subject']*100:.2f} | {v['by_seed']*100:.2f} | "
                     f"{v['by_hp']*100:.2f} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Aggregate and test the JSONL results.")
    p.add_argument("--results", required=True, help="directory of worker_*.jsonl files")
    p.add_argument("--metric", default="accuracy", choices=["accuracy", "macro_f1"])
    p.add_argument("--method", default="maet_at", help="focus method for the gap breakdowns")
    p.add_argument("--normalizer", default=None)
    p.add_argument("--out", default=None, help="write the markdown report here")
    args = p.parse_args(argv)

    df = load_results(args.results)
    if args.normalizer:
        df = df[df.normalizer == args.normalizer]

    parts = [f"# SEED-VII results ({args.metric})",
             "",
             f"rows: {len(df)} | cells: {sorted(df.cell.unique())} | "
             f"methods: {sorted(df.method.unique())} | seeds: {sorted(df.seed.unique())} | "
             f"normalizers: {sorted(df.normalizer.unique())}",
             "",
             "Every number below is a mean over the **full 18-config hyper-parameter",
             "grid**; the grid is never maximised over."]

    unverified = sorted(df[~df.verified].method.unique())
    if unverified:
        parts += ["", f"> **Unverified instantiations:** {', '.join(unverified)}. "
                      "These are not reproductions of the cited papers -- see the class "
                      "docstrings in `seedvii/models.py`."]

    for cell in ("S1", "S2", "S3", "S3p", "S4"):
        if cell in set(df.cell.unique()):
            parts.append(report_leaderboard(df, cell, args.metric))

    if {"S1", "S2", "S3", "S4"} & set(df.cell.unique()):
        parts.append(report_axes(df, args.metric))
    if "S3" in set(df.cell.unique()):
        parts.append(report_c0(df, "S3", args.metric))
        parts.append(report_variance(df, "S3", args.metric))
    if {"S3p", "S4"} <= set(df.cell.unique()):
        parts.append(report_c1(df, args.metric))
        parts.append(report_per_emotion_gap(df, args.method))
        parts.append(report_per_clip(df, args.method, args.metric))

    text = "\n".join(parts) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
