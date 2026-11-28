"""select_arm reads the EEG-only score of multimodal rows when asked to."""
import importlib.util
import json
import os

import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "select_arm.py")


@pytest.fixture(scope="module")
def sa():
    spec = importlib.util.spec_from_file_location("select_arm", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(d, modality, acc, eeg_acc=None):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "w0.jsonl"), "w") as fh:
        for s in range(1, 21):
            r = {"cell": "S3", "modality": modality, "accuracy": acc, "best_val": 0.5,
                 "job_id": f"S3|0|s{s}|maet|cfgA|per_session|{modality}"}
            if eeg_acc is not None:
                r["eeg_only"] = {"accuracy": eeg_acc, "macro_f1": eeg_acc,
                                 "per_class_acc": [eeg_acc] * 7}
            fh.write(json.dumps(r) + "\n")


def test_a_multimodal_arm_cannot_be_chosen_under_an_eeg_only_metric(sa, tmp_path):
    """Its best_val was scored with the eye. Choosing on it while testing
    without the eye let md_maet (val 0.48) beat EEG-only arms (val ~0.43) with
    the lowest EEG-only test number of the four."""
    _write(tmp_path / "base", "eeg", 0.42)
    _write(tmp_path / "md", "both", 0.46, eeg_acc=0.40)
    arms, by_val, _ = sa.choose([str(tmp_path / "base"), str(tmp_path / "md")],
                                metric="eeg_accuracy")
    assert not arms[1]["usable"] and "eye" in arms[1]["why"]
    assert by_val["name"] == "base"


def test_under_plain_accuracy_a_multimodal_arm_is_read_as_it_ran(sa, tmp_path):
    _write(tmp_path / "base", "eeg", 0.42)
    _write(tmp_path / "md", "both", 0.46, eeg_acc=0.40)
    arms, _, _ = sa.choose([str(tmp_path / "base"), str(tmp_path / "md")])
    assert arms[1]["test"] == pytest.approx(46.0)


def test_rows_that_cannot_answer_the_metric_are_not_counted(sa, tmp_path):
    _write(tmp_path / "old", "both", 0.46)          # predates the eye-withheld pass
    arms, _, _ = sa.choose([str(tmp_path / "old")], metric="eeg_accuracy")
    assert not arms[0]["usable"]
