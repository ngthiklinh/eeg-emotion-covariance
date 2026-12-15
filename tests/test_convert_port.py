import os
import pickle
import sys

import numpy as np
import scipy.io

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import convert as CE  # noqa: E402
import convert as CF  # noqa: E402


def test_faced_resamples_and_drops_mastoids(tmp_path):
    src = tmp_path / "Processed_data"
    src.mkdir()
    t = np.arange(7500) / 250.0
    a = np.zeros((28, 32, 7500))
    a[:, :, :] = np.sin(2 * np.pi * 10 * t)            # 10 Hz everywhere
    a[:, 30:, :] = 999.0                                # mastoid rows, must vanish
    a[3, 0, :] += 5.0                                   # clip 4, channel 0: offset
    with open(src / "sub004.pkl", "wb") as fh:
        pickle.dump(a, fh)
    CF.faced_main(["--src", str(src), "--out", str(tmp_path / "out")])
    m = scipy.io.loadmat(tmp_path / "out" / "EEG_Preprocessed" / "5.mat")
    keys = sorted((k for k in m if not k.startswith("__")), key=int)
    assert keys == [str(i) for i in range(1, 29)]
    x = m["1"]
    assert x.shape == (30, 6000) and np.abs(x).max() < 2.0
    f = np.fft.rfftfreq(6000, 1 / 200)[np.argmax(np.abs(np.fft.rfft(x[0])))]
    assert abs(f - 10.0) < 0.1
    assert abs(m["4"][0, 1000:5000].mean() - 5.0) < 0.1   # clip order kept
    assert "5\tsub004" in (tmp_path / "out" / "SUBJECTS.tsv").read_text()


def test_faced_refuses_wrong_shape(tmp_path):
    src = tmp_path / "p"
    src.mkdir()
    with open(src / "sub000.pkl", "wb") as fh:
        pickle.dump(np.zeros((28, 30, 7500)), fh)
    try:
        CF.faced_main(["--src", str(src), "--out", str(tmp_path / "o")])
    except ValueError as exc:
        assert "expected" in str(exc)
    else:
        raise AssertionError("a (28, 30, 7500) array must be refused")


def _emo(root, sub, a, eeg_level=True):
    d = root / "derivatives" / f"sub-{sub}" / "ses-vid"
    if eeg_level:
        d = d / "eeg"
    d.mkdir(parents=True)
    np.save(d / f"sub-{sub}_ses-vid_task-emotion_reorder.npy", a)


def test_emoeegmc_axis_order_and_skips(tmp_path):
    a = np.random.default_rng(0).standard_normal((64, 21, 6000))   # (chn, vid, T)
    a[:, 4, :] = 3.0
    _emo(tmp_path, "07", a)
    _emo(tmp_path, "56", a.copy(), eeg_level=False)                # no eeg/ level
    _emo(tmp_path, "57", np.zeros((64, 15, 6000)), eeg_level=False)
    CE.emo_main(["--src", str(tmp_path / "derivatives"), "--out", str(tmp_path / "out"),
             "--pattern", "sub-*/ses-vid/**/*_reorder.npy"])
    out = tmp_path / "out" / "EEG_Preprocessed"
    assert sorted(os.listdir(out)) == ["56.mat", "7.mat"]
    m = scipy.io.loadmat(out / "7.mat")
    assert m["5"].shape == (64, 6000) and np.allclose(m["5"], 3.0)
    assert "sub-57" in (tmp_path / "out" / "SKIPPED.tsv").read_text()
