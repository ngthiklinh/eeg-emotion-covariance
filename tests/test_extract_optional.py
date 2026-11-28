"""extract_de / extract_cov on a converted dataset: no eye features, and no
released EEG_Features to borrow the window count from."""
import os
import sys

import numpy as np
import scipy.io

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import extract_cov as EC  # noqa: E402
import extract_de as ED  # noqa: E402


def _prep(root, n_ch=6):
    os.makedirs(root / "EEG_Preprocessed")
    rng = np.random.default_rng(0)
    scipy.io.savemat(root / "EEG_Preprocessed" / "1.mat",
                     {str(c): rng.standard_normal((n_ch, 6000)) for c in (1, 2)})


def test_de_without_eye_or_reference(tmp_path):
    _prep(tmp_path)
    ED.main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "f"), "--lds"])
    m = scipy.io.loadmat(tmp_path / "f" / "EEG_Features" / "1.mat")
    assert m["de800lds_1"].shape == (7, 5, 6)
    assert not os.path.exists(tmp_path / "f" / "EYE_Features")
    assert (tmp_path / "f" / "FEATURE").read_text().strip() == "de800lds"


def test_cov_without_eye_or_reference(tmp_path):
    _prep(tmp_path)
    EC.main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "c"), "--lds"])
    m = scipy.io.loadmat(tmp_path / "c" / "EEG_Features" / "1.mat")
    assert m["cov800lds_1"].shape == (7, 5, 21)          # 6 * 7 / 2
    assert (tmp_path / "c" / "FEATURE").read_text().strip() == "cov800lds"


# ------------------------------------------- --last-seconds (amendment A8) --

def _long(root, n_ch=6, n=12000):
    os.makedirs(root / "EEG_Preprocessed")
    rng = np.random.default_rng(1)
    sig = {str(c): rng.standard_normal((n_ch, n)) for c in (1, 2)}
    scipy.io.savemat(root / "EEG_Preprocessed" / "1.mat", sig)
    return sig


def test_last_seconds_keeps_the_end_of_each_clip_de(tmp_path):
    sig = _long(tmp_path)
    ED.main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "f"),
             "--lds", "--last-seconds", "30"])
    assert (tmp_path / "f" / "FEATURE").read_text().strip() == "de800l30lds"
    m = scipy.io.loadmat(tmp_path / "f" / "EEG_Features" / "1.mat")
    got = m["de800l30lds_1"]
    assert got.shape == (7, 5, 6)
    raw = ED.de_features(sig["1"][:, -6000:], 7, ED.WINDOW)
    want = ED.lds_smooth(raw.reshape(7, -1), ED.LDS_Q, ED.LDS_V0,
                         ED.LDS_PREDICT_FIRST).reshape(raw.shape)
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_last_seconds_keeps_the_end_of_each_clip_cov(tmp_path):
    sig = _long(tmp_path)
    EC.main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "c"),
             "--last-seconds", "30"])
    assert (tmp_path / "c" / "FEATURE").read_text().strip() == "cov800l30"
    m = scipy.io.loadmat(tmp_path / "c" / "EEG_Features" / "1.mat")
    want = EC.cov_features(sig["2"][:, -6000:], 7)
    np.testing.assert_allclose(m["cov800l30_2"], want, rtol=1e-5)


def test_last_seconds_skips_a_clip_shorter_than_the_crop(tmp_path):
    _long(tmp_path, n=4000)
    ED.main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "f"),
             "--last-seconds", "30"])
    m = scipy.io.loadmat(tmp_path / "f" / "EEG_Features" / "1.mat")
    assert not [k for k in m if not k.startswith("__")]
