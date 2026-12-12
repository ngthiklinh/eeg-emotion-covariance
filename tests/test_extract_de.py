"""The rebuilt features must reproduce the release at 256 and differ at 800.

Both halves matter.  If the 256 setting did not reproduce the release, the 800
setting would be measuring our bugs rather than the window length.  If the 800
setting did not differ, the experiment would be a no-op that still burns 360
jobs and still looks like a result.
"""
import os
import sys

import numpy as np
import pytest
import scipy.io

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import extract as E  # noqa: E402
import checks as V  # noqa: E402


def test_nfft_256_is_exactly_the_released_extraction():
    """verify_de's port matched the release at r=+0.999999; extract_de must be
    the same operator, or the control arm is not a control."""
    rng = np.random.default_rng(0)
    sig = rng.standard_normal((62, 3 * V.WINDOW)) * 8
    assert np.allclose(E.de_features(sig, 3, 256), V.de_seed_matlab(sig, 3))


def test_the_full_window_is_a_different_feature_set():
    rng = np.random.default_rng(1)
    sig = rng.standard_normal((10, 3 * V.WINDOW)) * 8
    short, full = E.de_features(sig, 3, 256), E.de_features(sig, 3, V.WINDOW)
    assert short.shape == full.shape == (3, 5, 10)
    assert np.isfinite(full).all()
    assert not np.allclose(short, full, atol=0.05)


def test_only_the_full_window_sees_the_whole_window():
    """The defect being corrected, stated as a test: change the last 544 samples
    and the released extraction does not notice."""
    rng = np.random.default_rng(2)
    sig = rng.standard_normal((4, V.WINDOW))
    other = sig.copy()
    other[:, 256:] = rng.standard_normal((4, V.WINDOW - 256)) * 30
    assert np.allclose(E.de_features(sig, 1, 256), E.de_features(other, 1, 256))
    assert not np.allclose(E.de_features(sig, 1, V.WINDOW),
                           E.de_features(other, 1, V.WINDOW))


def test_the_full_window_gives_delta_more_than_the_dc_bin():
    """At 256 points delta is 5 bins starting at DC; at 800 it is 16 bins, so
    the band stops being dominated by one of them."""
    assert int(1 / V.FS * 256) - 1 == 0 and int(4 / V.FS * 256) == 5
    lo, hi = int(1 / V.FS * V.WINDOW), int(4 / V.FS * V.WINDOW)
    assert (lo - 1, hi) == (3, 16)


def test_end_to_end_writes_a_loadable_feature_directory(tmp_path):
    rng = np.random.default_rng(3)
    n_win, clips = 2, 3
    src = tmp_path / "src"
    for sub in ("EEG_Preprocessed", "EEG_Features", "EYE_Features"):
        (src / sub).mkdir(parents=True)
    sig = {str(c): rng.standard_normal((62, n_win * V.WINDOW + 200)) * 8
           for c in range(1, clips + 1)}
    scipy.io.savemat(str(src / "EEG_Preprocessed" / "1.mat"), sig)
    scipy.io.savemat(str(src / "EEG_Features" / "1.mat"),
                     {f"de_{c}": np.zeros((n_win, 5, 62)) for c in range(1, clips + 1)})
    scipy.io.savemat(str(src / "EYE_Features" / "1.mat"),
                     {str(c): np.zeros((n_win, 33)) for c in range(1, clips + 1)})

    out = tmp_path / "out"
    E.de_main(["--data-dir", str(src), "--out-dir", str(out), "--nfft", "800"])

    # The eye side must be the SAME bytes, not a copy that could drift.
    assert os.path.islink(str(out / "EYE_Features"))
    m = scipy.io.loadmat(str(out / "EEG_Features" / "1.mat"))
    keys = sorted(k for k in m if not k.startswith("__"))
    assert keys == [f"de800_{c}" for c in (1, 2, 3)]
    for c in range(1, clips + 1):
        assert m[f"de800_{c}"].shape == (n_win, 5, 62)
    # Window count follows the release, not the signal length: the signal here
    # holds 200 extra samples that must not become a third window.
    assert m["de800_1"].shape[0] == n_win


def test_an_nfft_longer_than_the_window_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        E.de_main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "o"),
                "--nfft", "1600"])


def test_the_smoothing_constants_are_the_ones_recovered_from_the_release():
    """Scanning gave max|diff| = 0.00000 at these values on every clip. They are
    named constants rather than defaults buried in a call, because the whole
    claim that de800lds is 'the released pipeline with one thing changed' rests
    on them being the released ones."""
    assert (E.LDS_Q, E.LDS_V0, E.LDS_PREDICT_FIRST) == (1e-3, 0.1, False)


def test_lds_actually_smooths_what_extract_produces():
    import checks as L

    rng = np.random.default_rng(9)
    sig = rng.standard_normal((8, 20 * V.WINDOW)) * 8
    raw = E.de_features(sig, 20, 256)
    sm = L.lds_smooth(raw.reshape(20, -1), E.LDS_Q, E.LDS_V0,
                      E.LDS_PREDICT_FIRST).reshape(raw.shape)
    assert np.abs(np.diff(sm, axis=0)).mean() < np.abs(np.diff(raw, axis=0)).mean()


def test_the_lds_flag_names_the_feature_set_it_produces(tmp_path):
    """de800 and de800lds must not share a name: the runner keys both job_id and
    the .npz cache on it, so a collision would serve one under the other."""
    rng = np.random.default_rng(10)
    src = tmp_path / "src"
    for sub in ("EEG_Preprocessed", "EEG_Features", "EYE_Features"):
        (src / sub).mkdir(parents=True)
    scipy.io.savemat(str(src / "EEG_Preprocessed" / "1.mat"),
                     {"1": rng.standard_normal((62, 3 * V.WINDOW)) * 8})
    scipy.io.savemat(str(src / "EEG_Features" / "1.mat"),
                     {"de_1": np.zeros((3, 5, 62))})
    scipy.io.savemat(str(src / "EYE_Features" / "1.mat"), {"1": np.zeros((3, 33))})

    out = tmp_path / "out"
    E.de_main(["--data-dir", str(src), "--out-dir", str(out), "--nfft", "800", "--lds"])
    m = scipy.io.loadmat(str(out / "EEG_Features" / "1.mat"))
    assert [k for k in m if not k.startswith("__")] == ["de800lds_1"]


# --------------------------------------------------------------------------- #
#  Knobs for raising accuracy past the reproduction: LDS strength, multitaper
# --------------------------------------------------------------------------- #

def test_default_names_are_unchanged():
    """Every feature directory and job_id on disk was made under these names."""
    assert E.feature_name(800, True) == "de800lds"
    assert E.feature_name(256, True) == "de256lds"
    assert E.feature_name(800, False) == "de800"


def test_a_non_default_q_enters_the_name_without_a_dot():
    """The name becomes a MATLAB variable in the .mat file; '.' is illegal there."""
    for q, want in ((3e-3, "de800ldsq3em3"), (3e-4, "de800ldsq3em4"),
                    (1e-2, "de800ldsq1em2")):
        got = E.feature_name(800, True, q)
        assert got == want and "." not in got, got


def test_distinct_q_values_get_distinct_names():
    """The runner keys job_id and the .npz cache on this name."""
    names = {E.feature_name(800, True, q) for q in (3e-4, 1e-3, 3e-3, 1e-2)}
    assert len(names) == 4


def test_multitaper_enters_the_name():
    assert E.feature_name(800, True, tapers=5) == "de800mt5lds"


def test_zero_tapers_is_exactly_the_existing_extraction():
    rng = np.random.default_rng(30)
    sig = rng.standard_normal((6, 2 * V.WINDOW)) * 8
    assert np.allclose(E.de_features(sig, 2, 800, tapers=0), E.de_features(sig, 2, 800))
    assert np.allclose(E.de_features(sig, 2, 256, tapers=0), V.de_seed_matlab(sig, 2))


def test_multitaper_lowers_the_spread_of_the_power_estimate():
    """The only reason to try it. On white noise every window has the same true
    power, so the spread of the estimate across windows is pure estimator noise
    -- and it should be smaller when the whole window is weighted evenly."""
    rng = np.random.default_rng(31)
    sig = rng.standard_normal((1, 400 * V.WINDOW))
    hann = E.de_features(sig, 400, 800)[:, :, 0]          # (400, 5)
    mt = E.de_features(sig, 400, 800, tapers=5)[:, :, 0]
    ratio = mt.std(axis=0) / hann.std(axis=0)
    assert ratio.mean() < 0.95, ratio


def test_multitaper_is_refused_on_a_truncated_transform():
    with pytest.raises(ValueError, match="whole window"):
        E.de_features(np.zeros((2, V.WINDOW)), 1, 256, tapers=3)


def test_an_out_of_range_q_is_refused():
    with pytest.raises(ValueError):
        E.lds_suffix(0.0)
    with pytest.raises(ValueError):
        E.lds_suffix(1.5)


def test_lds_q_reaches_the_file_and_changes_the_features(tmp_path):
    rng = np.random.default_rng(32)
    src = tmp_path / "src"
    for sub in ("EEG_Preprocessed", "EEG_Features", "EYE_Features"):
        (src / sub).mkdir(parents=True)
    scipy.io.savemat(str(src / "EEG_Preprocessed" / "1.mat"),
                     {"1": rng.standard_normal((62, 12 * V.WINDOW)) * 8})
    scipy.io.savemat(str(src / "EEG_Features" / "1.mat"),
                     {"de_1": np.zeros((12, 5, 62))})
    scipy.io.savemat(str(src / "EYE_Features" / "1.mat"), {"1": np.zeros((12, 33))})

    E.de_main(["--data-dir", str(src), "--out-dir", str(tmp_path / "a"),
            "--nfft", "800", "--lds"])
    E.de_main(["--data-dir", str(src), "--out-dir", str(tmp_path / "b"),
            "--nfft", "800", "--lds", "--lds-q", "0.01"])
    a = scipy.io.loadmat(str(tmp_path / "a" / "EEG_Features" / "1.mat"))["de800lds_1"]
    b = scipy.io.loadmat(str(tmp_path / "b" / "EEG_Features" / "1.mat"))["de800ldsq1em2_1"]
    assert a.shape == b.shape
    # Weaker smoothing (larger q) must leave MORE window-to-window variation.
    assert np.abs(np.diff(b, axis=0)).mean() > np.abs(np.diff(a, axis=0)).mean()


def test_lds_q_without_lds_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        E.de_main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "o"),
                "--nfft", "800", "--lds-q", "0.01"])


def test_the_drop_tag_sits_where_extract_cov_puts_it():
    """Both extractors must name a channel-dropped feature set identically, or a
    script that knows one convention asks the runner for a name the other's
    files do not carry. That cost three arms of the artifact ablation: the
    features were extracted correctly and then nothing could load them."""
    import importlib.util
    import os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def load(name):
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(here, "scripts", f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    de = load("extract")
    assert de.feature_name(800, True, drop_tag="nof") == "de800noflds"
    assert de.feature_name(800, False, drop_tag="nof") == "de800nof"
    # the released defaults are untouched
    assert de.feature_name(800, True) == "de800lds"
    assert de.feature_name(256, False) == "de256"


def test_the_extractor_records_the_feature_name_it_used(tmp_path):
    """Assembling the feature name twice -- once in the extractor, once by hand
    in a runner script -- has cost two arms of this study. de800ldsnof against
    de800noflds, and cov800atsubjlds against cov800atsublds: extraction
    succeeded both times and the run loaded nothing, because the key prefix in
    the .mat files did not match what --feature asked for. The extractor now
    writes the name down and runners read it."""
    import importlib.util
    import os
    import numpy as np
    import scipy.io

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(
        "extract_de", os.path.join(here, "scripts", "extract.py"))
    ed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ed)

    raw = tmp_path / "raw"
    (raw / "EEG_Preprocessed").mkdir(parents=True)
    (raw / "EEG_Features").mkdir()
    (raw / "EYE_Features").mkdir()
    rng = np.random.default_rng(0)
    scipy.io.savemat(str(raw / "EEG_Preprocessed" / "1.mat"),
                     {"1": rng.standard_normal((62, 800 * 3))})
    scipy.io.savemat(str(raw / "EEG_Features" / "1.mat"),
                     {"de_1": rng.standard_normal((3, 5, 62))})
    out = tmp_path / "feat"
    assert ed.de_main(["--data-dir", str(raw), "--out-dir", str(out)]) == 0

    name = (out / "FEATURE").read_text().strip()
    keys = scipy.io.loadmat(str(out / "EEG_Features" / "1.mat"))
    assert f"{name}_1" in keys, sorted(k for k in keys if not k.startswith("__"))


def test_the_recorded_name_follows_the_flags(tmp_path):
    """The file has to track the name, not a constant, or it would be one more
    place to keep in step."""
    import importlib.util
    import os
    import numpy as np
    import scipy.io

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(
        "extract_de", os.path.join(here, "scripts", "extract.py"))
    ed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ed)

    raw = tmp_path / "raw"
    (raw / "EEG_Preprocessed").mkdir(parents=True)
    (raw / "EEG_Features").mkdir()
    (raw / "EYE_Features").mkdir()
    rng = np.random.default_rng(1)
    scipy.io.savemat(str(raw / "EEG_Preprocessed" / "1.mat"),
                     {"1": rng.standard_normal((62, 800 * 2))})
    scipy.io.savemat(str(raw / "EEG_Features" / "1.mat"),
                     {"de_1": rng.standard_normal((2, 5, 62))})
    out = tmp_path / "feat"
    assert ed.de_main(["--data-dir", str(raw), "--out-dir", str(out), "--lds"]) == 0
    assert (out / "FEATURE").read_text().strip() == "de800lds"
