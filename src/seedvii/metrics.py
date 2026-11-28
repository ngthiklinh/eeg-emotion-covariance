"""Pulling one scalar out of a result row.

Two of the three metrics are stored per row; ``balanced`` is *derived* from
``per_class_acc``.  That difference is invisible at the call site, and it bit:
``read_arm.py`` read metrics with ``row.get(metric)``, so ``--metric balanced``
found nothing and reported "holds 0 methods: no rows" -- pointing at the
results directory when the problem was the metric.  One shared implementation
means a metric added here is available to every reader at once.
"""
import math


METRICS = ("accuracy", "balanced", "macro_f1",
           "eeg_accuracy", "eeg_balanced", "eeg_macro_f1")
_BASE = ("accuracy", "balanced", "macro_f1")


def metric_value(row, metric):
    """One scalar in [0, 1] from a result row, or None when the row predates it.

    ``accuracy``  -- pooled over every test window.  Majority classes dominate,
                     and SEED-VII runs ~6.6k neutral windows against ~12.3k sad.
    ``balanced``  -- accuracy computed within each emotion, then averaged over
                     the seven unweighted.  Same split, same predictions; only
                     the weighting differs.  This is mean per-class recall.
    ``macro_f1``  -- already stored per row.
    ``eeg_*``     -- the same three with only the EEG given at test.  An
                     EEG-only row answers with its own metric; a multimodal row
                     answers only if it recorded a pass with the eye withheld
                     (modality-dropout runs do), and is None otherwise -- never
                     the multimodal score under an EEG name.
    """
    if metric.startswith("eeg_") and metric[4:] in _BASE:
        if row.get("modality") == "eeg":
            return metric_value(row, metric[4:])
        eo = row.get("eeg_only")
        return metric_value(eo, metric[4:]) if eo else None
    if metric == "accuracy":
        return row.get("accuracy")
    if metric == "macro_f1":
        return row.get("macro_f1")
    if metric == "balanced":
        pc = row.get("per_class_acc")
        if not pc:
            return None
        vals = [v for v in pc if v is not None and not math.isnan(v)]
        return sum(vals) / len(vals) if vals else None
    raise ValueError(f"unknown metric {metric!r}. Known: {', '.join(METRICS)}")
