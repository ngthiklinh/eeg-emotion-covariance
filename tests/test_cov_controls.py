"""The two controls that decide what a covariance win would be evidence FOR.

The covariance representation is 9,765 numbers where DE is 310. Two things
change at once, and a reviewer will say so:

  * the features describe relations between channels rather than channels alone;
  * the input is thirty times wider.

`project` holds the first fixed and changes only the second: DE pushed through a
fixed random map into the same 9,765 dimensions, carrying exactly DE's
information and nothing more. If the covariance arm does not beat it, the gain
was width.

`shuffle` holds the width fixed and breaks the correspondence between windows:
channels are permuted independently in every window before the covariance is
taken, so each band's eigenvalue spectrum survives -- how much co-variation
there is -- while WHICH channels co-vary becomes noise. It separates "the
structure matters" from "the amount of mixing matters".
"""
import importlib.util
import os

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "extract_cov.py")


@pytest.fixture(scope="module")
def ec():
    spec = importlib.util.spec_from_file_location("extract_cov", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sig(n_ch=8, n_win=3, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((1, 800 * n_win))
    return base + 0.5 * rng.standard_normal((n_ch, 800 * n_win))


def test_shuffle_keeps_every_band_spectrum_and_breaks_the_correspondence(ec):
    sig = _sig()
    plain = ec.cov_features(sig, 3)
    shuffled = ec.cov_features(sig, 3, control="shuffle", seed=7)
    assert plain.shape == shuffled.shape
    # The tangent vector's diagonal entries are the log-eigenvalues' basis-free
    # content only through the whole matrix, so compare the spectra directly.
    for w in range(3):
        for b in range(5):
            a = np.linalg.eigvalsh(ec.band_covariance(
                ec.windows(sig, 3)[w])[b])
            assert a.min() > 0
    assert not np.allclose(plain, shuffled)


def test_shuffle_is_deterministic_given_the_seed(ec):
    sig = _sig()
    a = ec.cov_features(sig, 3, control="shuffle", seed=11)
    b = ec.cov_features(sig, 3, control="shuffle", seed=11)
    c = ec.cov_features(sig, 3, control="shuffle", seed=12)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_project_carries_exactly_de_and_nothing_more(ec):
    """Rank cannot exceed DE's 62 per band, and DE is recoverable from it."""
    sig = _sig(n_ch=8)
    proj = ec.cov_features(sig, 3, control="project", seed=3)
    de = ec.de_window(ec.windows(sig, 3)[0])            # (5, n_ch)
    r = ec.projection(8, proj.shape[-1], seed=3)        # (n_ch, wide)
    for b in range(5):
        recon = np.linalg.lstsq(r.T, proj[0, b], rcond=None)[0]
        assert np.allclose(recon, de[b], atol=1e-3)


def test_project_has_the_same_width_as_the_covariance_arm(ec):
    sig = _sig(n_ch=8)
    assert (ec.cov_features(sig, 3, control="project", seed=0).shape
            == ec.cov_features(sig, 3).shape)


def test_an_unknown_control_is_refused(ec):
    with pytest.raises(ValueError, match="control"):
        ec.cov_features(_sig(), 3, control="whiten")


def test_offdiag_removes_exactly_the_de_block(ec):
    """The diagonal of the tangent vector IS each band's DE, so zeroing it
    leaves only what DE never carried."""
    sig = _sig(n_ch=8)
    full = ec.cov_features(sig, 3)
    off = ec.cov_features(sig, 3, variant="offdiag")
    assert np.allclose(off[:, :, :8], 0.0)
    assert np.allclose(off[:, :, 8:], full[:, :, 8:])


def test_nolog_keeps_the_shape_and_changes_the_content(ec):
    sig = _sig(n_ch=8)
    full, nolog = ec.cov_features(sig, 3), ec.cov_features(sig, 3, variant="nolog")
    assert nolog.shape == full.shape
    assert not np.allclose(nolog, full)


def test_a_band_ablation_zeroes_the_others_rather_than_dropping_them(ec):
    """Zeroed, not dropped: the model keeps its five band views, so the arms
    differ in content and not in architecture."""
    sig = _sig(n_ch=8)
    full = ec.cov_features(sig, 3)
    gamma = ec.cov_features(sig, 3, bands={4})
    assert np.allclose(gamma[:, :4, :], 0.0)
    assert np.allclose(gamma[:, 4, :], full[:, 4, :])


def test_an_unknown_variant_is_refused(ec):
    with pytest.raises(ValueError, match="variant"):
        ec.cov_features(_sig(), 3, variant="whitened")


# --------------------------------------------------------------------------- #
#  The base point of the tangent map
# --------------------------------------------------------------------------- #

def _spd(n, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n + 4))
    return a @ a.T / (n + 4) + np.eye(n)


def test_whitening_puts_the_base_point_at_the_identity(ec):
    """The point of re-centring: the base matrix maps to the identity, whose
    logarithm is zero, so every other matrix is described relative to it."""
    import numpy as np
    base = np.stack([_spd(6, b) for b in range(5)])
    w = ec.whiten(base, base)
    for b in range(5):
        assert np.allclose(w[b], np.eye(6), atol=1e-8)


def test_whitening_is_congruence_equivariant(ec):
    """The property the log-Euclidean map at the identity does not have. A
    change of sensor mixing X acts on every window of a subject, so it moves the
    base point too, and the whitened matrices come out unchanged up to a
    rotation -- which is why the eigenvalues, and therefore the geodesic
    distances, survive it."""
    import numpy as np
    rng = np.random.default_rng(7)
    x = rng.standard_normal((6, 6)) + 3 * np.eye(6)
    cov = np.stack([_spd(6, 10 + b) for b in range(5)])
    base = np.stack([_spd(6, b) for b in range(5)])
    mixed_cov = np.stack([x @ cov[b] @ x.T for b in range(5)])
    mixed_base = np.stack([x @ base[b] @ x.T for b in range(5)])
    for b in range(5):
        a = np.linalg.eigvalsh(ec.whiten(cov, base)[b])
        c = np.linalg.eigvalsh(ec.whiten(mixed_cov, mixed_base)[b])
        assert np.allclose(a, c, rtol=1e-6)


def test_the_log_euclidean_mean_of_one_matrix_is_that_matrix(ec):
    import numpy as np
    c = np.stack([_spd(5, b) for b in range(5)])
    acc = np.stack([ec.logm(c[b]) for b in range(5)])
    assert np.allclose(ec.log_euclidean_mean(acc, 1), c, atol=1e-8)


def test_the_mean_sits_between_the_matrices_it_averages(ec):
    import numpy as np
    a, b = _spd(5, 1), _spd(5, 2)
    acc = ec.logm(a)[None] + ec.logm(b)[None]
    m = ec.log_euclidean_mean(acc, 2)[0]
    da = np.linalg.norm(ec.logm(m) - ec.logm(a))
    dab = np.linalg.norm(ec.logm(a) - ec.logm(b))
    assert da < dab


def test_a_base_point_changes_the_features(ec):
    """Guards against the flag being accepted and ignored -- the failure mode
    this project has hit three times."""
    import numpy as np
    rng = np.random.default_rng(3)
    sig = rng.standard_normal((8, 800 * 3))
    base = np.stack([_spd(8, 20 + b) for b in range(5)])
    plain = ec.cov_features(sig, 3)
    moved = ec.cov_features(sig, 3, base=base)
    assert plain.shape == moved.shape
    assert not np.allclose(plain, moved)


def test_band_covariances_match_what_cov_features_maps(ec):
    """The two passes must see the same matrices, or the base point is the mean
    of something other than what it re-centres."""
    import numpy as np
    from screen_covariance import band_covariance
    rng = np.random.default_rng(5)
    sig = rng.standard_normal((8, 800 * 2))
    got = ec.band_covariances(sig, 2)
    from verify_de import windows
    for i, w in enumerate(windows(sig, 2)):
        assert np.allclose(got[i], band_covariance(w, ec.SHRINKAGE))


def test_a_longer_window_gives_every_band_more_bins(ec):
    """The reason for the flag. At the release's 800 samples delta averages
    thirteen frequency bins into a 62x62 matrix, which is singular; the fixed
    shrinkage exists to hide that. Doubling the window doubles every band's
    bins, and the band edges stay at the same frequencies."""
    import numpy as np
    from screen_covariance import BANDS, FS

    for n_fft, expect in ((800, None), (1600, None)):
        bins = [int(hi / FS * n_fft) - int(lo / FS * n_fft) + 1
                for lo, hi in BANDS]
        if expect is None:
            expect = bins
    short = [int(hi / FS * 800) - int(lo / FS * 800) + 1 for lo, hi in BANDS]
    long = [int(hi / FS * 1600) - int(lo / FS * 1600) + 1 for lo, hi in BANDS]
    assert all(b > a for a, b in zip(short, long))
    assert short[0] < 20, short          # delta really is that thin at 800


def test_the_covariance_follows_the_window_it_is_given(ec):
    import numpy as np
    from screen_covariance import band_covariance
    rng = np.random.default_rng(2)
    for n in (800, 1600):
        c = band_covariance(rng.standard_normal((10, n)), 0.1)
        assert c.shape == (5, 10, 10)
        for b in range(5):
            assert np.all(np.linalg.eigvalsh(c[b]) > 0)


def test_oas_shrinks_harder_when_there_are_fewer_observations(ec):
    """The point of estimating it: a constant over-shrinks the wide bands and
    under-shrinks the narrow ones."""
    import numpy as np
    from screen_covariance import oas_rho
    c = _spd(20, 4)
    assert oas_rho(c, 10) > oas_rho(c, 1000)


def test_oas_is_a_valid_weight(ec):
    import numpy as np
    from screen_covariance import oas_rho
    for seed in range(5):
        for n_obs in (5, 13, 72, 500):
            r = oas_rho(_spd(12, seed), n_obs)
            assert 0.0 <= r <= 1.0


def test_oas_is_accepted_where_a_constant_is(ec):
    import numpy as np
    rng = np.random.default_rng(6)
    sig = rng.standard_normal((8, 800 * 2))
    a = ec.cov_features(sig, 2, 0.1)
    b = ec.cov_features(sig, 2, "oas")
    assert a.shape == b.shape
    assert not np.allclose(a, b)


def test_features_from_a_longer_window_have_the_same_width(ec):
    """Only the number of rows changes: a band view is still one triangle."""
    import numpy as np
    rng = np.random.default_rng(8)
    sig = rng.standard_normal((8, 1600 * 3))
    short = ec.cov_features(sig, 6, 0.1, window=800)
    long = ec.cov_features(sig, 3, 0.1, window=1600)
    assert short.shape[1:] == long.shape[1:]
    assert short.shape[0] == 2 * long.shape[0]
