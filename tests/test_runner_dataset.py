import pytest

from seedvii.arms import _by_code
from seedvii.runner import Job, config_for_job, main


def _job(**kw):
    base = dict(cell="S4", seed=0, fold_pos=0, method="maet", hp_pos=9,
                normalizer="per_session", modality="eeg")
    base.update(kw)
    return Job(**base)


def test_seedvii_job_id_unchanged():
    jid = _job().id("S4_s01_r00")
    assert jid == "S4|0|S4_s01_r00|maet|d64_lr3e-05_wd0.0001|per_session|eeg"


def test_faced_job_id_is_distinct_and_parses():
    jid = _job(dataset="faced").id("S4_s01_r00")
    assert jid.endswith("|dsfaced")
    assert _by_code(jid.split("|")[7:]) == {"ds": "faced"}


def test_config_carries_the_class_count():
    class A:
        patience = 25
    assert config_for_job(_job(dataset="faced"), A(), "cpu").n_classes == 9
    assert config_for_job(_job(dataset="emoeegmc"), A(), "cpu").n_classes == 7
    assert config_for_job(_job(), A(), "cpu").n_classes == 7


@pytest.mark.parametrize("extra,msg", [
    (["--cells", "S2"], "only S3, S3p and S4"),
    (["--methods", "maet_at"], "only --methods maet"),
    (["--methods", "maet,linear"], "only --methods maet"),
    (["--modality", "both"], "--modality eeg"),
    (["--stim-disentangle"], "not wired"),
    (["--distill", "self"], "not wired"),
    (["--min-intensity", "0.5"], "not wired"),
    (["--preset", "option_a"], "not wired"),
])
def test_faced_refuses(extra, msg, tmp_path):
    with pytest.raises(SystemExit, match=msg):
        main(["--dataset", "faced", "--data-dir", str(tmp_path / "none"),
              "--out", str(tmp_path / "o"), "--cells", "S3", "--methods", "maet",
              "--dry-run", *extra])


def test_unknown_dataset_is_an_argparse_error(tmp_path):
    with pytest.raises(SystemExit):
        main(["--dataset", "seed", "--data-dir", str(tmp_path), "--dry-run"])


def test_cell_doc_names_the_dataset_clip_counts():
    from seedvii.config import CELL_DOC
    from seedvii.datasets import get_spec
    from seedvii.runner import cell_doc
    assert cell_doc("S4", get_spec("seedvii")) == CELL_DOC["S4"]
    faced = cell_doc("S4", get_spec("faced"))
    assert "28 clips" in faced and "73" not in faced and "UNSEEN" in faced
    assert "40.90" not in cell_doc("S3", get_spec("emoeegmc"))


def test_faced_accepts_the_linear_probe():
    """Amendment A3: --methods linear passes the dataset guard."""
    from types import SimpleNamespace
    from seedvii.runner import check_dataset
    check_dataset(SimpleNamespace(dataset="faced", preset=None, cells="S3,S3p,S4",
                                  methods="linear", modality="eeg"))


def test_faced_accepts_the_transformer():
    """Amendment A4: --methods transformer passes the dataset guard."""
    from types import SimpleNamespace
    from seedvii.runner import check_dataset
    check_dataset(SimpleNamespace(dataset="faced", preset=None, cells="S3",
                                  methods="transformer", modality="eeg"))
