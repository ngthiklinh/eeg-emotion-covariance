#!/usr/bin/env bash
# Runs behind every table and figure of the paper, one stage per result.
#
#   bash scripts/reproduce.sh STAGE
#
# Paths come from the environment:
#   PY        python interpreter                      (default: python)
#   SEEDVII   SEED-VII release (EEG_Preprocessed/, channel_62_pos.locs)
#   FACED     FACED release (Processed_data/)
#   EMOEEGMC  EmoEEG-MC release (derivatives/)
#   FEAT      where extracted features are written    (default: ./features)
#   W         concurrent jobs per GPU                 (default: 1)
#
# Every stage writes JSON lines to results/<name>/ and is resumable: a job
# already in the output directory is skipped. Readers are listed after each
# stage. Rules for reading (paired over subjects; established when the
# bootstrap CI excludes 0 AND Wilcoxon p < 0.05) are in docs/port/PREREG.md.
#
# Stages
#   features        DE and covariance for the three datasets
#   seedvii-main    Table 1, SEED-VII: S3 over the 18-configuration grid
#   seedvii-pair    Table 1 and Fig. 3, SEED-VII: S3p and S4 at configuration 9
#   port-loso       Table 1, FACED and EmoEEG-MC: S3 grid
#   port-pair       Table 1 and Fig. 3, FACED and EmoEEG-MC: S3p and S4 at FROZEN.md
#   ablation        Table 2: fixed configuration 9, controls and band subsets
#   models          Table 3: linear probe, Transformer, GCNCA
#   channel-drop    Table 4: frontal / temporal electrodes removed
#   why             Table 7 (RQ2): crop, montage, both, 20-subject draws
#   profile         Supplementary: windows per clip, effective rank
#   a9-norm         Amendment A9 part 1: S3p/S4 with the normaliser fitted on
#                   training clips only (all datasets) and fit_train (SEED-VII)
#   a9-corr         Amendment A9 part 2: correlation before the logarithm, S3
#   a9-window       Amendment A9 part 3: SEED-VII S3, windows chosen by position
#
# Table 5 (the film as the unit) needs no new run: after seedvii-pair and
# port-pair, read it with scripts/read_clip_gain.py (listed under those stages).
#   figures         all figures that do not need GPU runs
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-python}"
FEAT="${FEAT:-$PWD/features}"
W="${W:-1}"
STAGE="${1:?stage}"
LOCS="${LOCS:-${SEEDVII:-}/channel_62_pos.locs}"
mkdir -p "$FEAT" results

MAET=(--methods maet --normalizers per_session --maet-semantics paper
      --max-epochs 15 --modality eeg)
SV=(--eye-dims nopupil)          # SEED-VII rows: EEG only, eye features not read
GRID12="9,10,11,12,13,14,15,16,17,30,31,32"

need () { [ -n "${!1:-}" ] || { echo "set $1"; exit 1; }; }

sv () {                          # SEED-VII run: $1 feature, $2 out, rest flags
  local f="$1" o="$2"; shift 2
  "$PY" -m seedvii.runner --data-dir "$FEAT/DS-$f" --feature "$f" "${SV[@]}" \
    --workers-per-gpu "$W" --out "results/$o" "$@" || echo "FAILED $o"
}

xsv () {                         # SEED-VII extraction: $1 de|cov, $2 name, rest flags
  local k="$1" n="$2"; shift 2
  [ -f "$FEAT/DS-$n/FEATURE" ] && return 0
  "$PY" "scripts/extract_$k.py" --data-dir "$SEEDVII" --out-dir "$FEAT/DS-$n" --lds "$@"
}

frozen () { sed -n "s/^$1 hp_pos: *\([0-9]*\).*/\1/p" docs/port/FROZEN.md; }

case "$STAGE" in
features)
  need SEEDVII; need FACED; need EMOEEGMC
  xsv de de800lds; xsv cov cov800lds
  "$PY" -I scripts/convert_faced.py --src "$FACED/Processed_data" --out "$FEAT/port-faced"
  "$PY" -I scripts/convert_emoeegmc.py --src "$EMOEEGMC/derivatives" --out "$FEAT/port-emoeegmc" \
    --pattern "sub-*/ses-vid/**/*_reorder.npy"
  for ds in faced emoeegmc; do
    "$PY" scripts/extract_de.py  --data-dir "$FEAT/port-$ds" --out-dir "$FEAT/port-$ds-de"  --lds
    "$PY" scripts/extract_cov.py --data-dir "$FEAT/port-$ds" --out-dir "$FEAT/port-$ds-cov" --lds
  done ;;

seedvii-main)
  sv de800lds  win800lds "${MAET[@]}" --cells S3 --seeds 0,1,2
  sv cov800lds cov_grid  "${MAET[@]}" --cells S3 --seeds 0,1,2
  echo "read: $PY scripts/select_arm.py results/win800lds results/cov_grid --cell S3 --hp-grid paper" ;;

seedvii-pair)
  sv de800lds  kdg_base "${MAET[@]}" --cells S3p,S4 --seeds 0,1,2 --hp-positions 9
  sv cov800lds covg     "${MAET[@]}" --cells S3p,S4 --seeds 0,1,2 --hp-positions 9
  echo "read: $PY scripts/read_arm.py results/kdg_base results/covg --cell S4  (and S3p)"
  echo "      $PY scripts/read_gap.py results/covg --against results/kdg_base"
  echo "      $PY scripts/read_gap_metric.py results/kdg_base results/covg --n-classes 7 --metric balanced"
  echo "      $PY scripts/read_clip_gain.py results/kdg_base results/covg --dataset seedvii   (Table 5)" ;;

port-loso|port-pair)
  for ds in faced emoeegmc; do
    C=(--dataset "$ds" "${MAET[@]}" --seeds 0,1,2)
    if [ "$STAGE" = port-loso ]; then
      cells=(--cells S3); tag=loso
    else
      hp=$(frozen "$ds"); [ -n "$hp" ] || { echo "no '$ds hp_pos:' in FROZEN.md"; exit 1; }
      cells=(--cells S3p,S4 --hp-positions "$hp"); tag=pair
    fi
    for rep in de cov; do
      "$PY" -m seedvii.runner --data-dir "$FEAT/port-$ds-$rep" --feature "${rep}800lds" \
        "${C[@]}" "${cells[@]}" --workers-per-gpu "$W" --out "results/port/$ds/${rep}_$tag" \
        || echo "FAILED $ds ${rep}_$tag"
    done
  done
  echo "read: $PY scripts/select_arm.py results/port/<ds>/de_loso results/port/<ds>/cov_loso --cell S3"
  echo "      $PY scripts/read_gap.py results/port/<ds>/cov_pair --against results/port/<ds>/de_pair --n-classes <k>"
  echo "      $PY scripts/read_clip_gain.py results/port/<ds>/de_pair results/port/<ds>/cov_pair --dataset <ds>   (Table 5)" ;;

ablation)
  need SEEDVII
  xsv cov cov800offdiaglds --variant offdiag
  xsv cov cov800nologlds   --variant nolog
  xsv cov cov800shuflds    --control shuffle
  for b in 1 2 3 4 5; do xsv cov "cov800b${b}lds" --bands "$b"; done
  F=("${MAET[@]}" --cells S3 --hp-positions 9 --seeds 0,1,2)
  sv de800lds  base9 "${F[@]}"
  sv cov800lds cov9  "${F[@]}"
  sv cov800offdiaglds cov9offdiag "${F[@]}"
  sv cov800nologlds   cov9nolog   "${F[@]}"
  sv cov800shuflds    cov9shuf    "${F[@]}"
  for b in 1 2 3 4 5; do sv "cov800b${b}lds" "cov9b${b}" "${F[@]}"; done
  echo "read: $PY scripts/read_ablation.py --cell S3 --seeds 0,1,2" ;;

models)
  # SEED-VII
  L=(--methods linear --normalizers per_session --max-epochs 15 --modality eeg
     --hp-grid wide --hp-positions "$GRID12" --seeds 0 --cells S3)
  sv de800lds  lin_de  "${L[@]}"
  sv cov800lds lin_cov "${L[@]}"
  T=(--methods transformer --normalizers per_session --max-epochs 15 --modality eeg
     --hp-positions 9 --seeds 0,1,2 --token-axis band --cells S3)
  sv de800lds  archb_transformer    "${T[@]}"
  sv cov800lds covarchb_transformer "${T[@]}"
  G=(--methods gcnca_bibm --normalizers per_session --max-epochs 15 --modality eeg --seeds 0,1,2)
  sv de800lds  a6/gcnca_de_s3  "${G[@]}" --cells S3
  sv cov800lds a6/gcnca_cov_s3 "${G[@]}" --cells S3
  # S3p/S4 at the configuration DE's inner validation chose in S3:
  #   $PY scripts/select_arm.py results/a6/gcnca_de_s3 --cell S3
  if [ -n "${GCNCA_HP:-}" ]; then
    sv de800lds  a6/gcnca_de_pair  "${G[@]}" --cells S3p,S4 --hp-positions "$GCNCA_HP"
    sv cov800lds a6/gcnca_cov_pair "${G[@]}" --cells S3p,S4 --hp-positions "$GCNCA_HP"
  else
    echo "GCNCA S3p/S4 skipped: set GCNCA_HP to the position select_arm reports and rerun"
  fi
  # FACED and EmoEEG-MC: linear probe and Transformer
  for ds in faced emoeegmc; do
    for rep in de cov; do
      "$PY" -m seedvii.runner --data-dir "$FEAT/port-$ds-$rep" --feature "${rep}800lds" \
        --dataset "$ds" "${L[@]}" --workers-per-gpu "$W" --out "results/port/$ds/lin_$rep" \
        || echo "FAILED $ds lin_$rep"
      "$PY" -m seedvii.runner --data-dir "$FEAT/port-$ds-$rep" --feature "${rep}800lds" \
        --dataset "$ds" --cells S3 --methods transformer --normalizers per_session \
        --max-epochs 15 --modality eeg --token-axis band --hp-grid wide --hp-positions "$GRID12" --seeds 0 \
        --workers-per-gpu "$W" --out "results/port/$ds/tf_$rep" || echo "FAILED $ds tf_$rep"
    done
  done
  echo "read: $PY scripts/select_arm.py <de_dir> <cov_dir> --cell S3   (each pair above)" ;;

channel-drop)
  need SEEDVII
  for pair in "frontal nof" "temporal not" "frontal,temporal noft"; do
    set -- $pair
    xsv de  "de800${2}lds"  --drop "$1" --montage "$LOCS"
    xsv cov "cov800${2}lds" --drop "$1" --montage "$LOCS"
    sv "de800${2}lds"  "de_$2"  "${MAET[@]}" --cells S3 --hp-positions 9 --seeds 0
    sv "cov800${2}lds" "cov_$2" "${MAET[@]}" --cells S3 --hp-positions 9 --seeds 0
  done
  echo "read: $PY scripts/read_arm.py results/de_nof results/cov_nof --cell S3  (and not, noft)" ;;

why)
  need SEEDVII
  FACED30="FP1,FP2,FZ,F3,F4,F7,F8,FC1,FC2,FC5,FC6,CZ,C3,C4,T7,T8,CP1,CP2,CP5,CP6,PZ,P3,P4,P7,P8,PO3,PO4,OZ,O1,O2"
  F=("${MAET[@]}" --cells S3 --hp-positions 9 --seeds 0,1,2)
  for row in "l30|--last-seconds 30" "ch30|--channels $FACED30 --montage $LOCS" \
             "ch30l30|--channels $FACED30 --montage $LOCS --last-seconds 30"; do
    tag="${row%%|*}"; flags="${row#*|}"
    for rep in de cov; do
      # shellcheck disable=SC2086
      xsv "$rep" "${rep}800${tag}lds" $flags
      sv "${rep}800${tag}lds" "a8/seedvii/${rep}_${tag}" "${F[@]}"
    done
  done
  # 20 subjects drawn once: numpy default_rng(20261127).choice(ids, 20, replace=False)
  SUB_faced="15,18,24,34,36,39,50,53,66,76,83,85,87,90,92,96,106,109,110,123"
  SUB_emoeegmc="7,10,13,15,21,23,28,30,33,34,36,40,43,44,45,46,48,50,56,58"
  for ds in faced emoeegmc; do
    hp=$(frozen "$ds"); subj="SUB_$ds"
    for rep in de cov; do
      src="$FEAT/port-$ds-$rep"; out="$FEAT/sub20-$ds-$rep"
      if [ ! -f "$out/FEATURE" ]; then
        mkdir -p "$out/EEG_Features"; cp "$src/FEATURE" "$out/"
        for s in ${!subj//,/ }; do ln -sf "$src/EEG_Features/$s.mat" "$out/EEG_Features/$s.mat"; done
      fi
      "$PY" -m seedvii.runner --data-dir "$out" --feature "${rep}800lds" --dataset "$ds" \
        "${MAET[@]}" --cells S3 --hp-positions "$hp" --seeds 0,1,2 --workers-per-gpu "$W" \
        --out "results/a8/$ds/${rep}_sub20" || echo "FAILED $ds ${rep}_sub20"
    done
  done
  echo "read: $PY scripts/read_a8.py results/a8/seedvii/de_l30 results/a8/seedvii/cov_l30 \\"
  echo "        results/base9 results/cov9 --hp 64,3e-05,0.0001 --upper 4.22" ;;

profile)
  need SEEDVII
  "$PY" scripts/dataset_profile.py --data-dir "$SEEDVII" --name seedvii --out docs/port/out/profile_seedvii.json
  for ds in faced emoeegmc; do
    "$PY" scripts/dataset_profile.py --data-dir "$FEAT/port-$ds" --name "$ds" --out "docs/port/out/profile_$ds.json"
  done ;;

a9-norm)
  for norm in per_session_trainclips:n1 fit_train:n2; do
    n="${norm%%:*}"; tag="${norm#*:}"
    sv de800lds  "a9/seedvii/de_pair_$tag"  "${MAET[@]/per_session/$n}" --cells S3p,S4 --seeds 0,1,2 --hp-positions 9
    sv cov800lds "a9/seedvii/cov_pair_$tag" "${MAET[@]/per_session/$n}" --cells S3p,S4 --seeds 0,1,2 --hp-positions 9
  done
  for ds in faced emoeegmc; do
    hp=$(frozen "$ds"); [ -n "$hp" ] || { echo "no '$ds hp_pos:' in FROZEN.md"; exit 1; }
    for rep in de cov; do
      "$PY" -m seedvii.runner --data-dir "$FEAT/port-$ds-$rep" --feature "${rep}800lds" \
        --dataset "$ds" "${MAET[@]/per_session/per_session_trainclips}" --seeds 0,1,2 \
        --cells S3p,S4 --hp-positions "$hp" --workers-per-gpu "$W" \
        --out "results/a9/$ds/${rep}_pair_n1" || echo "FAILED $ds ${rep}_pair_n1"
    done
  done
  echo "read: $PY scripts/read_gap.py results/a9/<ds>/cov_pair_n1 --against results/a9/<ds>/de_pair_n1 --n-classes <k>"
  echo "      $PY scripts/read_clip_gain.py results/a9/<ds>/de_pair_n1 results/a9/<ds>/cov_pair_n1 --dataset <ds>" ;;

a9-corr)
  need SEEDVII
  xsv cov cov800corrlds --variant corr
  sv cov800corrlds a9/seedvii/cov_corr "${MAET[@]}" --cells S3 --hp-positions 9 --seeds 0,1,2
  for ds in faced emoeegmc; do
    hp=$(frozen "$ds"); d="$FEAT/port-$ds-cov-corr"
    [ -f "$d/FEATURE" ] || "$PY" scripts/extract_cov.py --data-dir "$FEAT/port-$ds" --out-dir "$d" --lds --variant corr
    "$PY" -m seedvii.runner --data-dir "$d" --feature "$(cat "$d/FEATURE")" --dataset "$ds" \
      "${MAET[@]}" --cells S3 --hp-positions "$hp" --seeds 0,1,2 --workers-per-gpu "$W" \
      --out "results/a9/$ds/cov_corr" || echo "FAILED $ds cov_corr"
  done
  echo "read: $PY scripts/read_arm.py results/base9 results/a9/seedvii/cov_corr --cell S3  (and against cov9)" ;;

a9-window)
  for sel in all:last7 last7:last7 spread7:last7; do
    for rep in de cov; do
      sv "${rep}800lds" "a9/seedvii/${rep}_win_${sel/:/-}" "${MAET[@]}" --cells S3 \
        --hp-positions 9 --seeds 0,1,2 --window-select "$sel"
    done
  done
  echo "read: $PY scripts/read_arm.py results/a9/seedvii/de_win_<sel> results/a9/seedvii/cov_win_<sel> --cell S3" ;;

figures)
  mkdir -p fig
  "$PY" scripts/plot_overview.py --out-dir fig
  "$PY" scripts/plot_gap3.py --out-dir fig        # reads docs/port/out/gap_*.json
  echo "Fig. 2 and 4 and the supplementary channel-drop figure read results/:"
  echo "  scripts/plot_paper.py, plot_brain.py, plot_channel_drop.py" ;;

*) echo "unknown stage $STAGE"; exit 1 ;;
esac
