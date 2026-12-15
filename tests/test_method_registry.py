"""Every method the runner accepts must be a method the models module builds.

These two lists drifted apart and cost a run: models.py registered ``rgnn_at``,
the runner's ``ALL_S3_METHODS`` did not, and ``--methods rgnn_at`` was refused
at startup while ``rgnn`` and ``hcnn`` completed in the same script. The failure
was loud but the script carried on, so it surfaced only when the results
directory turned out to be empty hours later.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from seedvii.models import (NON_TORCH_METHODS, _TORCH_METHODS,  # noqa: E402
                            _UNIMPLEMENTED, build_model)
from seedvii.montage import SEED_GRID  # noqa: E402
from seedvii.runner import ALL_S3_METHODS, MISSING_S3_METHODS  # noqa: E402

#: Which methods need the montage file, and what width each accepts.
NEEDS_MONTAGE = ("rgnn", "rgnn_at", "hcnn", "hcnn_at")


@pytest.fixture(scope="module")
def locs_path(tmp_path_factory):
    labels = [x for row in SEED_GRID for x in row if x]
    rows = [f"{i + 1}\t{-170.0 + 5 * i}\t{0.1 + 0.006 * i}\t{lab}"
            for i, lab in enumerate(labels)]
    p = tmp_path_factory.mktemp("m") / "channel_62_pos.locs"
    p.write_text("\n".join(rows) + "\n")
    return str(p)


#: Buildable but deliberately not offered through ``--methods``. Empty since
#: ``linear`` was offered as a probe: a linear read of a representation is the
#: one number that owes nothing to a choice of architecture, which is exactly
#: what a claim about a representation needs.
NOT_OFFERED = set()


def test_the_runner_accepts_exactly_what_the_models_module_builds():
    buildable = (set(_TORCH_METHODS) | set(NON_TORCH_METHODS)) - NOT_OFFERED
    assert set(ALL_S3_METHODS) == buildable, (
        "the runner's method list and models._TORCH_METHODS disagree; "
        "--methods would refuse a method that builds, or accept one that does "
        "not. A newly registered model must be added to ALL_S3_METHODS, or "
        "listed in NOT_OFFERED here with the reason.")


def test_every_unimplemented_method_is_named_as_missing():
    assert set(MISSING_S3_METHODS) == set(_UNIMPLEMENTED)


def test_no_method_is_both_accepted_and_missing():
    assert not (set(ALL_S3_METHODS) & set(MISSING_S3_METHODS))


@pytest.mark.parametrize("method", [m for m in ALL_S3_METHODS if m != "knn"])
def test_every_accepted_method_actually_builds(method, locs_path):
    arch = {"montage_path": locs_path} if method in NEEDS_MONTAGE else {}
    model = build_model(method, {"embed_dim": 32}, 19, eeg_dim=310, arch=arch)
    assert model is not None
