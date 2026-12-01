# Port: reading rules fixed before any FACED or EmoEEG-MC training job

Fixed: 2026-11-10, in the commit that adds this file, before any training job
on either dataset. Plan: `docs/superpowers/plans/2026-11-10-faced-emoeegmc-port.md`.

## Pipeline

Unchanged from SEED-VII: `--methods maet --maet-semantics paper --normalizers
per_session --max-epochs 15`, warmup 10, cosine, patience 25, AdamW, batch 256,
grad clip 1.0, the 18-configuration paper grid, 3 inner-validation subjects,
covariance shrinkage 0.1, 4 s windows at 200 Hz, the five SEED-VII bands, LDS.

Three of these choices (semantics `paper`, `per_session`, 15 epochs) were fixed
on SEED-VII test accuracy. On FACED and EmoEEG-MC they are fixed in advance, so
these runs are their out-of-sample test. `per_session` equals `per_subject`
here: both datasets are one session per subject.

## Data

- FACED: 123 subjects, 28 clips, 9 classes (chance 11.11 %), 30 scalp channels
  (mastoid rows dropped), resampled 250 → 200 Hz.
- EmoEEG-MC: video context only, 56 subjects with all 21 video trials
  (sub-55, 57, 59, 60 excluded for missing trials), 21 clips, 7 classes
  (chance 14.29 %), 64 channels, 200 Hz.

## Cells and seeds

LOSO (`S3`), LOSO-Seen (`S3p`), LOSO-Unseen (`S4`). Seeds 0, 1, 2. Rounds: 3
per seed on both datasets.

## Configuration

- LOSO: all 18 configurations; each representation selects its own by inner
  validation (`select_arm.py`), as on SEED-VII.
- LOSO-Seen / LOSO-Unseen: ONE configuration for both representations, DE's
  inner-validation choice in that dataset's LOSO run, written to `FROZEN.md`
  and committed before any covariance `S3p`/`S4` job starts.

If the cost gate (plan Task 8 Step 5) forces a cheaper design, the user picks
it and the choice is recorded below as a dated amendment before the run.

## Questions

Paired over subjects. A difference is established only when the bootstrap CI
excludes 0 AND Wilcoxon p < 0.05.

- Q1. Stimulus gap under DE: `S3p − S4` (`read_gap.py`, DE pair directory).
- Q2. Representation under LOSO: covariance − DE in `S3` (`select_arm.py`).
- Q3. Does covariance change the gap: gap(cov) − gap(DE) (`read_gap.py --against`).
- Q4. Retention under each representation (`read_gap.py`), floor = chance.

Every number is reported whatever its sign or size. Nothing above changes after
a result is seen; a change after that point is a deviation, reported with its
date and reason.

## Amendments

### A1, 2026-11-12: exploratory width and capacity controls

Added after the EmoEEG-MC Q1-Q4 results were read, before any of these jobs ran.
They are exploratory. They test one alternative explanation of Q2: that
covariance wins because it is wider and its model has more parameters (about
10x at d64 on EmoEEG-MC), not because of what it encodes. They do not change
any reading of Q1-Q4. Every row is reported whatever it shows.

All rows use cell `S3`, seeds 0, 1, 2, and one fixed configuration per
dataset: `hp_pos 9` on SEED-VII (the configuration of the paper's ablation
table) and the `FROZEN.md` configuration on EmoEEG-MC and FACED. Each row is
read paired over subjects with `read_arm.py --hp <that configuration>`,
against DE and against full covariance at the same configuration. The
established rule is unchanged.

- C1. Channel-shuffled covariance: channels permuted in every window before
  the covariance (`extract_cov.py --control shuffle`, control seed 0). Same
  width and parameter count as covariance. EmoEEG-MC, and FACED once its
  configuration is frozen. SEED-VII already has it (`results/cov9shuf`).
- C2. Covariance on 11 channels: Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2,
  Cz, the 10-20 subset chosen here for symmetric coverage of every lobe. Its
  width is 5 x 66 = 330, against DE's 310 (SEED-VII) or 320 (EmoEEG-MC) on all
  channels. DE on the same 11 channels (55) is added as a reference.
  SEED-VII and EmoEEG-MC.
- C3. DE outer product: for each window and band, the upper triangle of
  v v^T, where v is that band's DE vector (the de800lds values), with sqrt(2)
  on the off-diagonal entries as in the covariance vector. It has covariance's
  width and layout but only DE's information. SEED-VII and EmoEEG-MC.

Expected if width or capacity explained Q2: C1 and C3 near full covariance.
Expected if the inter-channel coupling explains it: C1 and C3 at or below DE.
C2 is one-sided: C2 at or above DE (at about DE's width, from 11 of 62-64
electrodes) rules width out; C2 below DE is ambiguous, since it also loses
electrodes, and is reported as such.

### A2, 2026-11-12: channel-drop artifact control (exploratory)

Added after A1's SEED-VII and EmoEEG-MC rows and FACED's DE results were read,
before any of these jobs ran. It repeats the paper's channel-drop table on the
two new datasets. Frontal electrodes carry blinks and saccades, and lateral
temporal electrodes carry jaw and neck muscle. Both are locked to the film, so
they could produce a gain that is not neural.

Groups are defined by electrode name, by one rule for every montage:

- frontal: Fp*, AF*, and F followed by a digit or z (not FC or FT);
- temporal: FT*, T followed by a digit, TP*.

On SEED-VII this rule gives exactly the paper's groups (14 frontal, 6
temporal). On EmoEEG-MC it gives 18 frontal (adding AF7, AF8, F9, F10) and 8
temporal (adding TP9, TP10). On FACED it gives 7 frontal (Fp1, Fp2, Fz, F3, F4,
F7, F8) and 2 temporal (T7, T8).

Rows: no frontal, no temporal, neither. Both representations are recomputed
from each reduced montage. All rows use cell `S3`, seeds 0, 1, 2, and the
`FROZEN.md` configuration (EmoEEG-MC `hp_pos 15`, FACED `hp_pos 17`). The
all-electrode row is the LOSO run at that configuration. The paper's table used
one seed; three are used here.

Reading: covariance − DE within each row, paired over subjects with
`read_arm.py --hp`. The gain is said to survive the removal when covariance −
DE in the "neither" row is established above zero. If it is established in the
all-electrode row but not in "neither", the result is reported as the gain
depending on frontal or temporal electrodes, which artifacts could explain.

### A3, 2026-11-13: the remaining SEED-VII analyses (exploratory)

Added after Q1-Q4 on both datasets, A1 and A2 were read, before any of these
jobs ran. It ports the SEED-VII analyses not yet run on the new datasets, so
that RQ1 and RQ2 are answered with the same tables. Every row is reported
whatever it shows.

Already readable without new jobs, and reported under A3: covariance − DE in
`S3p` and in `S4` at the `FROZEN.md` configuration (RQ2 asks for both matched
cells), and FACED retention with the floor at the majority-class rate
(4/28 = 14.29 %, the neutral clips; on EmoEEG-MC majority equals chance).

New jobs:

- T. Ablation of the covariance representation, the paper's ablation table.
  Rows: off-diagonal only (`--variant offdiag`), no tangent-space map
  (`--variant nolog`), subject-centred map (`--tangent-at subject`), and each
  band alone (`--bands 1` ... `--bands 5`). Width unchanged in every row. Cell
  `S3`, seeds 0-2, the `FROZEN.md` configuration, both datasets. Read with
  `read_arm.py --hp` against DE and against full covariance at that
  configuration.
- C3 on FACED: the DE outer product (width 2,325, covariance's). C2 is not run
  on FACED: covariance on the 11 channels is 330 wide against DE's 150 on 30
  channels, so it cannot rule width out from below as it does on SEED-VII.
- L. Linear probe, the paper's model-dependence row and the linear block of its
  main table. `--methods linear`, the same 12 configurations as on SEED-VII
  (`--hp-grid wide`, positions 9-17 and 30-32), seed 0. `S3`: each
  representation selects its own configuration by inner validation
  (`select_arm.py`). `S3p` + `S4`: one configuration for both, DE's linear
  inner-validation choice, written to `FROZEN.md` and committed before those
  jobs, seed 0, all rounds. Read as Q1-Q4.

Not ported: the transformer and GCNCA rows of the model table. On SEED-VII
the transformer had to use band tokens and the GCNCA row is not the published
model, so neither tests the published architecture there either; RGNN and HCNN
cannot take covariance. The eye-feature, distillation and SD-MAET arms stay
SEED-VII only (plan, "Out of scope").

Reading for T, by the paper's own logic: a row established below full
covariance shows the gain depends on what that row removes; a row not
different from it shows that component is not needed.

### A4, 2026-11-14: transformer row of the model table (exploratory)

Added after A3's linear probe was read, which found no covariance gain on
EmoEEG-MC, before any of these jobs ran. It ports the transformer row of the
paper's model table, as run there (`scripts/run_arch_transformer.sh`): the
vanilla transformer, band tokens (`--token-axis band`) for both
representations, cell `S3`, seeds 0, 1, 2, one configuration. The
configuration is the `FROZEN.md` one (EmoEEG-MC `hp_pos 15`, FACED
`hp_pos 17`), as in A1-A3. DE on channel tokens is added as a reference, as
on SEED-VII, to show what the band axis costs DE. GCNCA is not ported (A3).

Reading: covariance − DE on band tokens, paired with `read_arm.py --hp`,
established by the usual rule. The band-token cost is DE band − DE channel.
Both are reported whatever they show.

### A5, 2026-11-18: transformer with its own configuration, FACED (exploratory)

Added after A4 was read, before any of these jobs ran. A4 found covariance
below DE on FACED with the transformer (−2.04 pp), the only reversal in the
port, at a configuration frozen for MAET and never selected for the
transformer. A5 asks whether that reversal survives configuration selection.

- FACED only. On EmoEEG-MC all three A4 transformer rows sat 2-3 pp above
  chance, so selection there could not separate the representations.
- Vanilla transformer, band tokens (`--token-axis band`), DE and covariance,
  cell `S3`, seed 0, the 12 width-64 configurations the linear probe used in
  A3 (`--hp-grid wide`, positions 9-17 and 30-32).
- Each representation selects its own configuration by inner validation
  (`select_arm.py`); covariance − DE is paired at those choices and
  established by the usual rule.

Reading, fixed now: if covariance − DE is still established below 0, the A4
reversal stands and the transformer row on FACED reads against covariance.
If it is not established, or established above 0, A4's reversal is reported
as specific to the MAET configuration. A4's numbers are reported either way.

### A6, 2026-11-25: GCNCA and CLISA as published, SEED-VII (exploratory)

Added at the author's request after the paper's model table was read, before
any of these jobs ran. The model table carries GCNCA as this project's own
instantiation and CLISA not at all. A6 builds both from their papers, read in
full (`docs/paper/READING_NOTES.md`: `jiang2021gcnca`; `shen2023clisa`,
Sections 3, 4.3, 4.4 and Table 1). SEED-VII only. Author's choices,
2026-11-25: GCNCA on covariance with one node per electrode; CLISA as its own
pipeline, one row; cells `S3`, `S3p` and `S4`.

**GCNCA (Jiang et al., BIBM 2021, Section III-C).** Method `gcnca_bibm`; the
old `gcnca` stays as it is and keeps its rows.
- Graph over the 62 electrodes. DE: each node carries its 5 band values.
  Covariance: each node carries its own row of every band's tangent-space
  matrix (62 x 5 = 310 values), rebuilt from the stored vector (diagonal, then
  off-diagonals divided by sqrt 2). This keeps the electrode axis; it is our
  choice, the paper has no covariance input.
- Learnable symmetric adjacency A (stored as W, used as (W + W^T) / 2),
  Kipf normalisation D^-1/2 (A + I) D^-1/2 with D from the absolute row sums
  (as the harness's RGNN), two GCN layers, batch norm after the input and
  after each GCN layer, leaky ReLU, channel attention after the graph layers,
  softmax(W H + B) over the nodes applied elementwise to H, sum pooling, one
  linear layer. Not stated in the paper and fixed here: A initialised to the
  identity, attention softmax taken over the node axis, no dropout.
- The paper's L2 penalty on all weights including A becomes the harness's
  decoupled weight decay (AdamW), which also reaches A. Optimiser, batch size
  and epochs are the harness's (AdamW, 15 epochs), as for RGNN and HCNN
  (wording corrected the same day, before any job ran: the harness uses AdamW,
  not Adam with an L2 term); the paper tuned only width, learning rate and weight
  decay, which is the harness's 18-configuration grid.
- `S3`: seeds 0, 1, 2, all 18 configurations, each representation selects by
  inner validation. `S3p` and `S4`: seeds 0, 1, 2 at DE's `S3` choice for both
  representations, as for MAET. `--normalizers per_session --max-epochs 15
  --modality eeg`, the features of Table I (`DS-de800lds`, `DS-cov800lds`).

**CLISA (Shen et al., TAFFC 2023).** Its own pipeline on the EEG signal, not
on the released features; one row, no covariance variant.
- Input: `EEG_Preprocessed` (200 Hz, microvolts). The paper's denoising,
  reimplemented in Python because it ran in Matlab: a channel with more than
  30 % of samples above three times the trial's median absolute value is
  interpolated from its three nearest electrodes (`channel_62_pos.locs`); a
  jump of more than 100 uV between consecutive samples is replaced by the
  previous value. Then a 4-47 Hz band-pass and common average reference. The
  whole trial is used, as the paper does on SEED.
- Contrastive stage, SEED column of Table 1: spatial filters K1 = 16 of size
  62, temporal filters K2 = 16 of length P1 = 48; projector with average
  pooling S = 24, ELU, depthwise spatial (CK2 = 32) and temporal (C^2 K2 = 64,
  length P2 = 4) convolutions; stratified normalisation of the encoder input,
  the pooled output and the projector's temporal output; NT-Xent loss. Samples
  of 30 s with a 15 s step. One minibatch per pair of training subjects, one
  sample of the same time segment from every training clip of both subjects;
  all pairs per epoch. Adam, learning rate 7e-4, weight decay 0.015, cosine
  annealing with three warm restarts (four cycles of 25 epochs), up to 100
  epochs, early stopping after 30 epochs without a gain in validation
  accuracy. Not stated in the paper and fixed here: temperature 0.1;
  validation accuracy is top-1 retrieval of the positive among the 2N - 1
  other samples, on the fold's inner-validation subjects and training clips.
- Prediction stage: the trained encoder on 1 s windows, DE of each of the
  256 outputs, LDS smoothing within each trial (the harness's smoother),
  adaptive feature normalisation (training mean and variance, updated with
  the test subject's data as it arrives, weight on the training statistics
  0.99^t after t test windows), an MLP 256-30-30-7 with ReLU, Adam, learning
  rate 5e-4, batch 256, up to 100 epochs, early stopping after 30 epochs on
  inner-validation accuracy. Weight decay is selected from 0.005, 0.011,
  0.025, 0.056 and 0.125 by inner-validation accuracy.
- Folds are the harness's (`seedvii.splits.build_folds`): the same training,
  validation and test subjects and clips as every other row. `S3p` and `S4`
  share the training block of each round, so one model per round and test
  subject is trained and scored on both. `S3`: seeds 0, 1, 2. `S3p` and `S4`:
  seed 0 only, because each fold trains a contrastive stage; the linear probe's
  matched cells in A3 set the precedent.

**Reading, fixed now.**
- GCNCA: covariance − DE in each cell, paired over subjects, established by the
  usual rule. Its DE row in `S3` is set beside the published 38.68 %
  descriptively; no test against a published mean.
- CLISA: its accuracy in each cell, set beside the published 38.27 %
  descriptively; its stimulus gap and retention by `read_gap`'s rule, against
  DE with MAET at the same seed, paired over subjects. CLISA's contrastive
  stage pairs subjects who watched the same clip, so its gap is the one most
  directly tied to the shared stimuli; whatever it shows is reported.
- Every number is reported whatever it shows. Neither row is called a
  reproduction: the code is ours, from the papers, and every row records
  `verified: false`.

### A7, 2026-11-25: CLISA's matched cells on rounds 0-3 (exploratory)

Added at the author's request after one timing fold and before any matched
CLISA job ran. The one `S3` fold that was timed (subject 1, seed 0, written to
`results/a6/clisa_smoke`, not a result row of A6) took 2,759 s, about 46
minutes, nearly all in the contrastive stage. A6's matched cells, 20 subjects
x 12 rounds at seed 0, would take about 92 hours on two workers.

- CLISA's `S3p` and `S4` run on rounds 0, 1, 2 and 3 only, the first four of
  the seed-0 schedule (`splits.loco_rounds` builds all 12 and truncates, so
  these are the same rounds as in the full run, addendum D4 option (c)). Every
  subject is scored in both cells of every kept round: 80 units.
- `S3` is unchanged: seeds 0, 1, 2, all 20 subjects.
- Reading as in A6, with one change: CLISA's gap and retention are paired
  against DE with MAET at seed 0 on the same four rounds, so both sides average
  the same rounds. CLISA's matched accuracies are reported as four-round means
  and are not set beside the twelve-round means of Table I as equals.
- The 25.54 % of the timing fold is not reported as a result and played no part
  in this choice, which was made on cost alone.

### A8, 2026-11-27: why the gain is larger on SEED-VII (exploratory)

Added after every result above was read, at the author's request, before any
of these jobs ran. It is post hoc: the question comes from the results. In
`S3` covariance leads DE by 14.47 points on SEED-VII and by 4.22 (EmoEEG-MC)
and 4.20 (FACED) on the other two (RESULTS.md). The datasets differ in more
than one property at once, so no single comparison across them can say which
property matters. Each row below instead changes ONE property of one dataset
to the value the others have, recomputes both representations, and keeps
everything else fixed.

Properties that differ, from DATA_FACTS.md and the feature files:

| | SEED-VII | FACED | EmoEEG-MC |
|---|---|---|---|
| signal per clip | whole clip, median 43 windows of 4 s | last 30 s, 7 windows | last 30 s, 7 windows |
| channels | 62 | 30 | 64 |
| subjects | 20 | 123 | 56 |
| released preprocessing | as released by SEED-VII | ICA, average reference | ICA, average reference |

Rows (cell `S3`, seeds 0, 1, 2, MAET as in every other row):

- crop: SEED-VII, the last 30 s of every clip, cut BEFORE windowing and LDS
  smoothing (`extract_*.py --last-seconds 30`), so both training and test
  windows come from the cropped signal, as on FACED and EmoEEG-MC.
- montage: SEED-VII, the 30 FACED scalp electrodes by name
  (`--channels`, list in `scripts/run_a8.sh`).
- both: crop and montage together.
- sub20: FACED and EmoEEG-MC, 20 subjects drawn once with
  `numpy.random.default_rng(20261127).choice(ids, 20, replace=False)`:
  FACED 15, 18, 24, 34, 36, 39, 50, 53, 66, 76, 83, 85, 87, 90, 92, 96, 106,
  109, 110, 123; EmoEEG-MC 7, 10, 13, 15, 21, 23, 28, 30, 33, 34, 36, 40, 43,
  44, 45, 46, 48, 50, 56, 58. LOSO runs among these 20 only, so 16 subjects
  train, as on SEED-VII. Features are the LOSO run's own files, linked.

Configuration: SEED-VII `--hp-positions 9` (d_e 64, lr 3e-5, wd 1e-4), the
fixed configuration of the paper's ablation and channel-drop tables; FACED and
EmoEEG-MC their `FROZEN.md` lines. Reference rows, no new jobs: SEED-VII the
`S3` runs at position 9 (`win800lds`, `cov_grid`, seeds 0-2); FACED and
EmoEEG-MC their LOSO runs at the `FROZEN.md` position, read on the same 20 test
subjects.

Reading, paired over the 20 subjects of the row, established as in Questions
(bootstrap CI excludes 0 AND Wilcoxon p < 0.05):

- g = covariance − DE in the row, and Δg = g(row) − g(reference).
- A SEED-VII row "reduces the gain" if Δg is established below 0. It "brings
  SEED-VII into the range of the other datasets" if in addition g(row) ≤ 4.22.
  Otherwise the property is reported as not accounting for the difference.
- A sub20 row "raises the gain" if Δg is established above 0; it "reaches
  SEED-VII's size" if in addition g(row) ≥ 12.27, the lower end of SEED-VII's
  interval.
- DE and covariance accuracies of every row are reported, so a change in g can
  be read as a change in either.

Caveat fixed now: the crop changes both the amount of training signal and the
part of each clip that is scored (its end), so a change in g there is not
attributed to either alone.

Descriptive part, no training (`scripts/dataset_profile.py`, all subjects of
each dataset): windows per clip and per subject, and per band the effective
rank of the subject's mean covariance (no shrinkage), divided by the channel
count. It shows whether the released preprocessing leaves fewer independent
spatial directions on FACED and EmoEEG-MC. Reported, never tested, and not
read as a cause.

Not run: ICA and average referencing applied to SEED-VII (the other datasets'
pipelines are not released in a form we can apply as theirs), and any change
to the number of clips per emotion (it changes the classes or the cells).

Every row is reported whatever it shows. In the paper the rows go to the
Discussion and the supplementary material; none changes Table I or the
abstract's headline numbers.

### A9, 2026-12-01: three checks asked for by a review (exploratory)

Added after every result above was read, at the author's request, before any
of these jobs ran and before the code they need is written. All three come from
a review of the manuscript, so they are post hoc. Three parts, each with its
own reading; every number is reported whatever it shows.

**Part 1. Normaliser fitted without the withheld clips (`S3p`, `S4`).**
The `per_session` normaliser computes each (subject, session) mean and std over
all of that session's windows once, before a fold's clips are split
(`train.py`, `_per_session_stats`). In `S4` the training subjects' statistics
therefore include their windows of the withheld clips (no labels), and the
held-out subject's include its scored windows. Two arms, both cells, both
representations:

- N1, `per_session_trainclips` (new): the same per-(subject, session)
  statistics, computed only on windows whose clip is in the fold's
  `train_clips`, for every subject including the held-out one, and applied to
  all of that subject's windows. This removes the withheld-clip path and
  changes nothing else, so it is the primary arm.
- N2, `fit_train` (existing): one mean and std over the training windows
  (training subjects, training clips), applied to every subject. This also
  drops per-session alignment, so a change under N2 is not attributed to the
  withheld clips alone.

Code before any job: N1 as a new value of `--normalizers`, with tests that (a)
no window of a clip outside `train_clips` enters any statistic, and (b) with
`train_clips` equal to all clips N1 reproduces `per_session` exactly.

Design: each dataset's existing matched-cell configuration (SEED-VII position
9, d_e 64, lr 3e-5, wd 1e-4; FACED and EmoEEG-MC their `FROZEN.md` lines),
seeds 0, 1, 2, all rounds, the same folds. Reference rows, no new jobs: the
`per_session` runs in `results/paper_src` (`kdg_base`, `covg`, `port/*/de_pair`,
`port/*/cov_pair`).

Reading, paired over subjects, established as in Questions:

- per arm, cell and dataset: DE, covariance, and Δ = covariance − DE;
- Δ(arm) − Δ(per_session) in `S4`, the change the normaliser makes to the gain;
- the film-level reading of `read_clip_gain.py` on the N1 runs.

Fixed now: N1's `S4` rows are added to Table 1 beside the `per_session` rows.
If N1's `S4` Δ on a dataset is not established where `per_session`'s was, the
abstract, contributions and conclusion state the unseen-clip claim for that
dataset as not established. N2 goes to the supplementary material.

**Part 2. Correlation before the logarithm (`S3`).**
After the matrix logarithm every entry depends on the whole matrix, so the
`offdiag` row of the ablation does not separate coupling between channels from
the power of each channel. New variant `corr` of `extract_cov.py`: each band's
covariance is scaled to a correlation matrix (D^-1/2 C D^-1/2) before
shrinkage and the logarithm; everything else as in `full`. Test before any job:
every `corr` matrix has a unit diagonal before shrinkage and is invariant to
rescaling any channel.

Design: the ablation table's setting (cell `S3`, one fixed configuration per
dataset as in A1/A3, seeds 0, 1, 2, all subjects), covariance `corr` only.
Reference rows, no new jobs: the ablation's DE and `full` rows.

Reading: `corr` − DE and `corr` − `full`, paired over subjects. "Coupling
alone carries the gain" if `corr` − DE is established above 0 and `corr` −
`full` is not established below 0. If `corr` − `full` is established below 0,
channel power contributes; both are reported in the ablation table.

**Part 3. Which part of the 30 s crop lowers the gain (`S3`, SEED-VII).**
A8's crop changed the training signal and the scored part of each clip at
once. Here features are extracted on the whole clip (LDS over the whole clip),
and windows are selected after windowing, so the scored windows are identical
across rows:

- R0, reference, no new jobs: train all windows, score all windows (A8's
  reference, g = +14.07).
- R1: train all windows, score the last 7 windows of each clip.
- R2: train the last 7 windows of each clip, score the last 7.
- R3: train 7 windows per clip spread evenly over the clip
  (`numpy.round(numpy.linspace(0, n - 1, 7))`), score the last 7.

7 windows is the count A8's 30 s crop left per clip. A clip with fewer than 7
windows keeps all of them in every row. Code before any job: window selection
by position for the training and the test split separately, with tests that
the scored windows are the same in R1, R2 and R3, and that R2 and R3 train on
the same number of windows.

Design: SEED-VII, position 9, seeds 0, 1, 2, 20 subjects, both
representations. Training subjects' validation windows follow the training
rule of the row.

Reading, g = covariance − DE in each row, Δg paired over subjects:

- R1 − R0: the effect of which part of the clip is scored;
- R3 − R1: the effect of training on 7 windows instead of all, positions
  spread over the clip;
- R2 − R3: the effect of where the 7 training windows lie, at equal count.

A part "lowers the gain" only if its Δg is established below 0. LDS over the
whole clip differs from A8's crop (LDS over the cropped signal), so R2 is
close to, not equal to, A8's crop row; the difference is reported.

**Cost**, from the `seconds` of the reference runs (one GPU):

| part | jobs | estimate |
|---|---|---|
| 1, N1, all three datasets | as the reference pairs | about 65 h |
| 1, N2, all three datasets | as the reference pairs | about 65 h |
| 2, `corr`, three datasets | `S3`, one configuration | a few hours |
| 3, SEED-VII | `S3`, three rows × two inputs | a few hours |

If the cost is too high, the author picks one of: N2 on SEED-VII only (about
31 h), or N1 and N2 on seed 0 only (about a third). The choice is recorded
here, dated, before the jobs run.

Chosen by the author, 2026-12-01, before any job: N1 on all three datasets,
N2 on SEED-VII only (about 96 h in all); Parts 2 and 3 as written.

Not run: a mixed-effects model with random effects for subjects and clips (the
two-way bootstrap of `read_clip_gain.py` stands in for it), and the
self-rating analysis (SEED-VII's ratings are recalled; it may follow as a
separate amendment).
