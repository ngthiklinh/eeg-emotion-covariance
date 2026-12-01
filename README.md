# eeg-emotion-covariance

Code for the paper *Spatial Covariance Representation for Cross-Subject EEG
Emotion Recognition on Seen and Unseen Stimuli*.

The repository is a harness for comparing EEG feature representations under a
fixed model and a fixed evaluation protocol. Every result is a pair of runs that
differ only in the input feature: differential entropy (DE), or band-wise
spatial covariance mapped to the tangent space. Each run is evaluated in three
cross-subject cells:

| Cell (code id) | Name in the paper | Test subject | Test clips |
| --- | --- | --- | --- |
| `S3`  | LOSO        | held out | also watched by the training subjects |
| `S3p` | LOSO-Seen   | held out | seen in training, matched to `S4`      |
| `S4`  | LOSO-Unseen | held out | held out from training altogether     |

`S3p` and `S4` share their training and validation subjects and differ only in
whether the test clips were seen in training. Their difference is the stimulus
gap.

Datasets: SEED-VII, FACED and EmoEEG-MC. The datasets are not included and are
not redistributed here; obtain each from its provider under its own licence.

## Layout

```
src/seedvii/        harness: data loading, splits, models, training, statistics
  runner.py         one entry point for every run (python -m seedvii.runner)
  splits.py         the S3 / S3p / S4 cells
  models.py         MAET, linear probe, Transformer, GCNCA
  stats.py          paired bootstrap CI and Wilcoxon test
  clip_tables/      clip labels and channel lists of FACED and EmoEEG-MC
scripts/
  convert_*.py      FACED / EmoEEG-MC releases to the harness layout
  extract_de.py     DE features (4 s windows, LDS smoothing)
  extract_cov.py    band-wise covariance, tangent-space map, controls, ablations
  select_arm.py     inner-validation choice of configuration, then the paired test
  read_arm.py       paired comparison of two runs at one configuration
  read_gap.py       stimulus gap and retention above chance
  read_gap_metric.py  the same with equal weight per emotion
  read_ablation.py  Table 2
  read_clip_gain.py Table 5: covariance minus DE with the film as the unit
  read_a8.py        Table 7 (why the gain differs between datasets)
  dataset_profile.py  windows per clip and effective rank of the covariance
  plot_*.py         figures, drawn at printed size with one style (figstyle.py)
  reproduce.sh      the runs behind each table and figure
docs/port/
  PREREG.md         pre-registration and its dated amendments
  FROZEN.md         configurations frozen before the matched cells were run
  out/              final readings used by the tables and Fig. 3
tests/              unit tests (pytest)
```

## Setup

```bash
pip install -e ".[dev]"
pip install matplotlib        # figures only
pytest
```

A CUDA GPU is needed for training. The tests run on a CPU.

## Using the harness

Extract features from a dataset laid out as `EEG_Preprocessed/<subject>.mat`
(SEED-VII as released; FACED and EmoEEG-MC after `convert_*.py`):

```bash
python scripts/extract_de.py  --data-dir DATA --out-dir FEAT/de  --lds
python scripts/extract_cov.py --data-dir DATA --out-dir FEAT/cov --lds
```

Run one representation in one or more cells:

```bash
python -m seedvii.runner --data-dir FEAT/cov --feature cov800lds --dataset seedvii \
  --cells S3 --methods maet --normalizers per_session --maet-semantics paper \
  --max-epochs 15 --modality eeg --seeds 0,1,2 --out results/cov
```

Without `--hp-positions` the runner trains the 18 configurations of the MAET
grid; `select_arm.py` then picks each representation's configuration by inner
validation and compares the two on the outer test folds:

```bash
python scripts/select_arm.py results/de results/cov --cell S3
python scripts/read_gap.py results/cov --against results/de --n-classes 7
```

A comparison is reported as established when the paired bootstrap CI over
subjects excludes 0 and the Wilcoxon signed-rank p is below 0.05.

Three runner options serve the checks of amendment A9 in `docs/port/PREREG.md`:
`--normalizers per_session_trainclips` fits the per-session statistics on the
fold's training clips only, so a withheld clip reaches no statistic;
`--window-select TRAIN:TEST` (`all:last7`, `last7:last7`, `spread7:last7`)
keeps windows by their position within each clip; and
`scripts/extract_cov.py --variant corr` scales each covariance to a
correlation matrix before shrinkage and the logarithm.

To add a representation, write an extractor that produces the same
`EEG_Features/<subject>.mat` layout and pass its name to `--feature`. To add a
dataset, add its entry to `src/seedvii/datasets.py` and its clip table to
`src/seedvii/clip_tables/`.

## Reproducing the paper

`scripts/reproduce.sh` lists one stage per table and figure, with the reader
to run afterwards:

```bash
export SEEDVII=/path/to/SEED-VII FACED=/path/to/FACED EMOEEGMC=/path/to/EmoEEG-MC
bash scripts/reproduce.sh features
bash scripts/reproduce.sh seedvii-main     # then: seedvii-pair, port-loso, port-pair, ...
```

`docs/port/out/` holds the final readings behind the stimulus-gap rows of
Table 1, Fig. 3, Table 5, Table 7 and the dataset profile, so these can be
checked without retraining.
The pre-registration (`docs/port/PREREG.md`) fixes the reading rules and records
each amendment with its date, committed before the runs it covers.
