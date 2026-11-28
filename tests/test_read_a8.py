"""scripts/read_a8.py: g per row, dg against the reference, the A8 verdicts."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import read_a8 as RA  # noqa: E402

HP = {"embed_dim": 64, "lr": 3e-05, "weight_decay": 0.0001}


def _dir(path, acc_by_subject, hp=HP):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "worker_000.jsonl"), "w") as fh:
        for s, a in acc_by_subject.items():
            for seed in (0, 1, 2):
                fh.write(json.dumps({"cell": "S3", "test_subject": s, "seed": seed,
                                     "accuracy": a, "hp": hp}) + "\n")
        fh.write(json.dumps({"cell": "S3", "test_subject": 1, "seed": 0, "accuracy": 0.9,
                             "hp": {**hp, "lr": 1e-4}}) + "\n")   # another config, ignored


def test_reduced_gain_is_read_against_the_reference(tmp_path, capsys):
    subj = range(1, 13)
    _dir(tmp_path / "rd", {s: 0.30 for s in subj})
    _dir(tmp_path / "rc", {s: 0.33 + 0.001 * s for s in subj})
    _dir(tmp_path / "fd", {s: 0.40 for s in subj})
    _dir(tmp_path / "fc", {s: 0.55 + 0.001 * s for s in subj})
    out = tmp_path / "o.json"
    RA.main([str(tmp_path / d) for d in ("rd", "rc", "fd", "fc")]
            + ["--hp", "64,3e-05,0.0001", "--upper", "4.22", "--json", str(out)])
    r = json.loads(out.read_text())
    assert abs(r["dg"]["mean"] - (-12.0)) < 1e-6
    assert r["dg"]["established"]
    # g(row) = 3.65 points <= 4.22, so the range clause applies
    assert r["verdict"] == ("reduces the gain; brings SEED-VII into the range "
                            "of the other datasets")
