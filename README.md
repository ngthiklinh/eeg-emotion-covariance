# eeg-emotion-covariance

The manuscript that uses this code, *Spatial Covariance Representation for
Cross-Subject EEG Emotion Recognition on Seen and Unseen Stimuli* (under review
at Journal of Neural Engineering), is in [`paper/manuscript.pdf`](paper/manuscript.pdf).
The reported results come from the code at tag `v1.0`.

This repository is a harness for comparing EEG feature representations under a
fixed model and a fixed evaluation protocol. Every result is a pair of runs that
differ only in the input feature: differential entropy (DE), or band-wise
spatial covariance mapped to the tangent space. Each run is evaluated in three
cross-subject cells:

| Cell (code id) | Name | Test subject | Test clips |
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
  convert.py        FACED and EmoEEG-MC releases to the harness layout
                    (commands: faced, emoeegmc)
  extract.py        features: de (4 s windows, LDS smoothing) and cov
                    (band-wise covariance, tangent-space map, controls, ablations)
  read.py           readers that turn result rows into the reported numbers
                    (select, arm, gap, gap-metric, clip-gain, ablation, a8,
                    a9-norm, a10, a11, profile, pair, collect)
  checks.py         checks of the DE extractor and the screens of alternatives
                    to DE (verify-de, verify-lds, screen-*)
  reproduce.sh      the runs behind each result, with the reader for each
  frozen.md         the fixed configuration used for the matched cells
readings/           final readings, one file per analysis
paper/              the manuscript (PDF)
tests/              unit tests (pytest)
```

## Setup

```bash
pip install -e ".[dev]"
pytest
```

A CUDA GPU is needed for training. The tests run on a CPU.

## Using the harness

Extract features from a dataset laid out as `EEG_Preprocessed/<subject>.mat`
(SEED-VII as released; FACED and EmoEEG-MC after `convert_*.py`):

```bash
python scripts/extract.py de  --data-dir DATA --out-dir FEAT/de  --lds
python scripts/extract.py cov --data-dir DATA --out-dir FEAT/cov --lds
```

Run one representation in one or more cells:

```bash
python -m seedvii.runner --data-dir FEAT/cov --feature cov800lds --dataset seedvii \
  --cells S3 --methods maet --normalizers per_session --maet-semantics paper \
  --max-epochs 15 --modality eeg --seeds 0,1,2 --out results/cov
```

Without `--hp-positions` the runner trains the 18 configurations of the MAET
grid; `read.py select` then picks each representation's configuration by inner
validation and compares the two on the outer test folds:

```bash
python scripts/read.py select results/de results/cov --cell S3
python scripts/read.py gap results/cov --against results/de --n-classes 7
```

A comparison is reported as established when the paired bootstrap CI over
subjects excludes 0 and the Wilcoxon signed-rank p is below 0.05.

Some runner options are only needed for the control analyses:
`--normalizers per_session_trainclips` fits the per-session statistics on the
fold's training clips only, so a withheld clip reaches no statistic;
`--window-select TRAIN:TEST` (`all:last7`, `last7:last7`, `spread7:last7`)
keeps windows by their position within each clip; and
`scripts/extract.py cov --variant corr` scales each covariance to a
correlation matrix before shrinkage and the logarithm. In addition, `--align-last 30` in both extractors keeps the
whole clip but trims its head so that the window grid matches that of
`--last-seconds 30`, and `--normalizers per_session_selected` computes the
per-session statistics on the windows that `--window-select` keeps.

To add a representation, write an extractor that produces the same
`EEG_Features/<subject>.mat` layout and pass its name to `--feature`. To add a
dataset, add its entry to `src/seedvii/datasets.py` and its clip table to
`src/seedvii/clip_tables/`.

## Reproducing the results

`scripts/reproduce.sh` lists one stage per analysis, with the reader
to run afterwards:

```bash
export SEEDVII=/path/to/SEED-VII FACED=/path/to/FACED EMOEEGMC=/path/to/EmoEEG-MC
bash scripts/reproduce.sh features
bash scripts/reproduce.sh seedvii-main     # then: seedvii-pair, port-loso, port-pair, ...
```

`readings/` holds the final readings, so the reported numbers can be checked
without retraining. `python scripts/read.py collect IN_DIR readings` builds it
from the individual reader outputs.

| File | What it holds |
| --- | --- |
| `stimulus_gap.json` | per-subject accuracy on seen and withheld clips, and the stimulus gap and retention with each window or each emotion weighted equally |
| `film_gain.json` | covariance minus DE with the film as the unit |
| `normaliser.json` | the matched cells with the normaliser fitted on training clips only, and with one normaliser fitted on the training subjects |
| `ablation.json` | correlation instead of covariance under LOSO, and the ablation rows on seen and withheld clips (SEED-VII) |
| `dataset_differences.json` | SEED-VII cropped to the last 30 s or to FACED's 30 electrodes, whole-clip features scored on fewer windows, the crop's window grid, and FACED and EmoEEG-MC on 20 subjects |
| `dataset_profile.json` | windows per clip and effective rank of the covariance |
