"""Does co-variation carry emotion information?  Screen before building.  No GPU.

Every architecture we have tried -- MAET, a channel-tokenised Transformer, that
Transformer with an adversary -- reads the *same 310 numbers per window*, and all
three land at ~30 %.  Rearranging those numbers is exhausted.

Connectivity is different in kind: instead of "how strong is channel A", it asks
"do channels A and B rise and fall together over time".  That quantity is not
present in any single window's 310 numbers, so it is genuinely new information
rather than a new inductive bias over old information.

Two matrices, both computable from the released features -- no raw signal needed:

    brain-brain   62 x 62   how each channel pair co-varies across the clip
    brain-eye     62 x 33   how each channel co-varies with each eye measure

The second is the one nobody has reported on this dataset, and it targets a gap
we measured but could not explain: adding EEG to eye makes the model *worse*
(41.70 % vs 44.94 % eye alone).  A weighted sum of two summary vectors -- which
is what the released fusion computes -- cannot express "channel A active AND
eye doing X", only "trust EEG this much, eye that much".

Cost of the idea, stated up front: co-variation needs a stretch of time, so the
unit becomes one clip rather than one 4 s window.  That is 80 samples per
subject instead of ~3,500.

    python scripts/screen_connectivity.py --data-dir /path/to/DatasetSEED-VII

Reads LOSO accuracy for four feature sets against chance (14.29 %) and against
clip-mean DE, which is the honest baseline at the same granularity.
"""
import argparse
import os
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from seedvii.config import CLIP_LABEL, SESSION_RANGES  # noqa: E402

N_BANDS, N_CHAN, N_EYE = 5, 62, 33
CHANCE = 100.0 / 7.0


def _corr(a, b=None):
    """Correlation across time.  a: (T, P) -> (P, P), or a,b -> (P, Q).

    Constant columns give 0 rather than NaN: a flat channel has no co-variation
    with anything, which is information, not a missing value.
    """
    a = a - a.mean(0, keepdims=True)
    sa = a.std(0, keepdims=True)
    sa[sa < 1e-9] = np.inf
    a = a / sa
    if b is None:
        return (a.T @ a) / len(a)
    b = b - b.mean(0, keepdims=True)
    sb = b.std(0, keepdims=True)
    sb[sb < 1e-9] = np.inf
    b = b / sb
    return (a.T @ b) / len(a)


def clip_features(data_dir, sid, min_windows=8):
    """Per clip: mean DE, brain-brain co-variation, brain-eye co-variation."""
    eeg_path = next((p for p in (os.path.join(data_dir, "EEG_Features", f"{sid}.mat"),
                                 os.path.join(data_dir, f"{sid}.mat")) if os.path.exists(p)), None)
    eye_path = next((p for p in (os.path.join(data_dir, "EYE_Features", f"{sid}.mat"),
                                 os.path.join(data_dir, f"{sid}(1).mat")) if os.path.exists(p)), None)
    if eeg_path is None or eye_path is None:
        return None
    em, ym = sio.loadmat(eeg_path), sio.loadmat(eye_path)

    iu = np.triu_indices(N_CHAN, 1)
    de_mean, cc_eeg, cc_eye, labels = [], [], [], []

    for rng in SESSION_RANGES:
        for clip in rng:
            k = f"de_LDS_{clip}"
            if k not in em or str(clip) not in ym:
                continue
            eeg = np.asarray(em[k], dtype=np.float64)          # (T, 5, 62)
            eye = np.asarray(ym[str(clip)], dtype=np.float64)  # (T, 33)
            T = min(eeg.shape[0], eye.shape[0])
            if T < min_windows:      # too short to estimate co-variation
                continue
            eeg, eye = eeg[:T], eye[:T]

            # Band-averaged channel activity over time: (T, 62).
            chan = eeg.mean(axis=1)

            de_mean.append(eeg.reshape(T, -1).mean(0))         # 310
            cc_eeg.append(_corr(chan)[iu])                     # 1891
            cc_eye.append(_corr(chan, eye).ravel())            # 62*33 = 2046
            labels.append(CLIP_LABEL[clip])

    if not labels:
        return None
    return (np.array(de_mean), np.array(cc_eeg), np.array(cc_eye),
            np.array(labels), np.full(len(labels), sid))


def _fold_sklearn(Xtr, ytr, Xte, n_comp, seed, C):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=n_comp, random_state=seed),
        # multi_class= was removed in recent sklearn; multinomial is the
        # default for multiclass with lbfgs, so passing it is both
        # unnecessary and a hard error on newer versions.
        LogisticRegression(max_iter=2000, C=C),
    )
    pipe.fit(Xtr, ytr)
    return pipe.predict(Xte)


def _fold_torch(Xtr, ytr, Xte, n_comp, seed, C, device):
    if device == "torch-cpu":
        device = "cpu"
    """The same fold on the GPU.  Must agree with _fold_sklearn -- see --check.

    sklearn minimises ``0.5||W||^2 + C * sum_i loss_i``.  Dividing through by
    ``C*n`` gives ``mean_loss + ||W||^2 / (2*C*n)``, which is the objective
    below.  Getting that constant wrong is the easy way to write a GPU path
    that runs fast and answers a different question, so --check exists.
    """
    import torch

    dt = torch.float32 if str(device).startswith("cuda") else torch.float64
    Xtr = torch.as_tensor(Xtr, dtype=dt, device=device)
    Xte = torch.as_tensor(Xte, dtype=dt, device=device)
    yt = torch.as_tensor(ytr, dtype=torch.long, device=device)

    # StandardScaler, fit on train only.
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, unbiased=False, keepdim=True)
    sd = torch.where(sd < 1e-12, torch.ones_like(sd), sd)
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    # PCA, fit on train only.  Randomised, like sklearn's 'auto' at this shape.
    torch.manual_seed(seed)
    c = Xtr.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(Xtr - c, q=min(n_comp + 10, *Xtr.shape), niter=7)
    V = V[:, :n_comp]
    Ztr, Zte = (Xtr - c) @ V, (Xte - c) @ V

    classes, yidx = torch.unique(yt, return_inverse=True)
    n, k = Ztr.shape
    W = torch.zeros(k, len(classes), dtype=dt, device=device, requires_grad=True)
    b = torch.zeros(len(classes), dtype=dt, device=device, requires_grad=True)
    lam = 1.0 / (2.0 * C * n)

    opt = torch.optim.LBFGS([W, b], max_iter=500, history_size=10,
                            tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.cross_entropy(Ztr @ W + b, yidx)
                + lam * (W * W).sum())
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return classes[(Zte @ W + b).argmax(1)].cpu().numpy()


def loso(X, y, subj, n_comp=96, seed=0, progress=False, device="cpu", C=0.1,
         per_subject=False):
    """Leave-one-subject-out accuracy.  Scaling and PCA are fit on TRAIN only.

    ``progress`` prints a fold counter.  Without it the whole 20-fold loop is
    silent for minutes and looks indistinguishable from a hang -- which is how
    it first read to a human watching it.

    ``device`` selects the backend.  "cpu" means sklearn, which is the
    reference implementation; "cuda" (or "cuda:1", ...) runs the identical fold
    in torch on that GPU.  "torch-cpu" runs the torch path on the CPU, which is
    how the two are compared without needing a GPU present.
    """
    subjects = np.unique(subj)
    accs, seen = [], []
    for s in subjects:
        tr, te = subj != s, subj == s
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        if progress:
            # A carriage return redraws one line on a terminal, but in a log
            # file it produces one enormous unreadable line -- and a detached
            # run is exactly when progress matters most.  Fall back to sparse
            # newlines when stdout is not a terminal.
            n = len(accs) + 1
            if sys.stdout.isatty():
                print(f"\r    fold {n:2d}/{len(subjects)}", end="", flush=True)
            elif n == 1 or n % 5 == 0 or n == len(subjects):
                print(f"    fold {n:2d}/{len(subjects)}", flush=True)
        k = min(n_comp, int(tr.sum()) - 1, X.shape[1])
        fold = _fold_sklearn if device == "cpu" else _fold_torch
        kw = {} if device == "cpu" else {"device": device}
        pred = fold(X[tr], y[tr], X[te], k, seed, C, **kw)
        accs.append(100.0 * (pred == y[te]).mean())
        seen.append(int(s))
    out = (float(np.mean(accs)), float(np.std(accs)), len(accs))
    # Per-subject values are what a PAIRED test needs.  Reporting only the mean
    # makes a difference look like a result when the subject-to-subject variance
    # (sd ~4-6) is shared between arms and would cancel under pairing.
    return out + (dict(zip(seen, accs)),) if per_subject else out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="DatasetSEED-VII")
    ap.add_argument("--subjects", type=int, default=20)
    ap.add_argument("--device", default="cpu",
                    help="cpu runs sklearn (the reference). cuda runs the "
                         "identical fold in torch on the GPU.")
    ap.add_argument("--check", action="store_true",
                    help="run the FIRST feature set on both backends and print "
                         "them side by side before doing anything else. A GPU "
                         "path that is fast and wrong is worse than a slow one.")
    args = ap.parse_args()

    parts = []
    for sid in range(1, args.subjects + 1):
        f = clip_features(args.data_dir, sid)
        if f is not None:
            parts.append(f)
            print(f"  subject {sid:2d}: {len(f[3])} clips", flush=True)
    if len(parts) < 2:
        sys.exit("need at least 2 subjects")

    de = np.vstack([p[0] for p in parts])
    ce = np.vstack([p[1] for p in parts])
    cy = np.vstack([p[2] for p in parts])
    y = np.concatenate([p[3] for p in parts])
    subj = np.concatenate([p[4] for p in parts])

    print(f"\n{len(y)} clips from {len(parts)} subjects   "
          f"de={de.shape[1]}  brain-brain={ce.shape[1]}  brain-eye={cy.shape[1]}")
    print(f"chance {CHANCE:.2f} %\n")

    sets = [
        ("clip-mean DE (baseline)", de),
        ("brain-brain co-variation", ce),
        ("brain-eye co-variation", cy),
        ("DE + brain-eye", np.hstack([de, cy])),
        ("DE + brain-brain + brain-eye", np.hstack([de, ce, cy])),
    ]
    if args.check:
        name, X = sets[0]
        print(f"cross-check on '{name}' ({X.shape[1]} dims)", flush=True)
        cpu = loso(X, y, subj, progress=True)[0]
        print(f"\r  cpu  (sklearn)      {cpu:6.2f} %", flush=True)
        gpu = loso(X, y, subj, progress=True, device=args.device)[0]
        print(f"\r  {args.device:4} (torch)        {gpu:6.2f} %", flush=True)
        gap = abs(gpu - cpu)
        print(f"  difference          {gap:6.2f} pp   "
              f"{'OK' if gap <= 1.0 else 'TOO LARGE -- do not trust the GPU rows'}")
        if gap > 1.0:
            return 1
        print(flush=True)

    print(f"{'feature set':32} {'LOSO acc':>10} {'sd':>7} {'vs chance':>10} "
          f"{'vs DE':>8}", flush=True)
    base = None
    for name, X in sets:
        print(f"  computing {name} ({X.shape[1]} dims)...",
              end="" if sys.stdout.isatty() else "\n", flush=True)
        m, sd, n = loso(X, y, subj, progress=True, device=args.device)
        if sys.stdout.isatty():
            print("\r" + " " * 60 + "\r", end="", flush=True)
        delta = "" if base is None else f"{m - base:+8.2f}"
        if base is None:
            base = m
        print(f"{name:32} {m:9.2f}% {sd:6.2f} {m - CHANCE:+9.2f} {delta:>8}",
              flush=True)

    print(f"\nRead the last two rows against the first. Connectivity is worth")
    print(f"building only if it ADDS over clip-mean DE -- beating chance alone")
    print(f"is not enough, since DE already does that.")
    print(f"\nNote: one clip per sample, so these are NOT comparable to the 31.7%")
    print(f"window-level number. The comparison that matters is within this table.")


if __name__ == "__main__":
    raise SystemExit(main())
