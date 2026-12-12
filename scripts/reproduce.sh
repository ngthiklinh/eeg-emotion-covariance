#!/usr/bin/env bash
# The runs behind each result, one stage per analysis.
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
# stage. Reading rule: paired over subjects; a difference is established when the
# bootstrap CI excludes 0 AND Wilcoxon p < 0.05.
#
# Stages
#   features        DE and covariance for the three datasets
#   seedvii-main    SEED-VII: S3 over the 18-configuration grid
#   seedvii-pair    SEED-VII: S3p and S4 at configuration 9
#   port-loso       FACED and EmoEEG-MC: S3 grid
#   port-pair       FACED and EmoEEG-MC: S3p and S4 at scripts/frozen.md
#   ablation        fixed configuration 9, controls and band subsets
#   models          linear probe, Transformer, GCNCA
#   channel-drop    frontal / temporal electrodes removed
#   why             crop, montage, both, 20-subject draws
#   profile         windows per clip, effective rank
#   a9-norm         S3p/S4 with the normaliser fitted on
#                   training clips only (all datasets) and fit_train (SEED-VII)
#   a9-corr         correlation before the logarithm, S3
#   a9-window       SEED-VII S3, windows chosen by position
#   a10             SEED-VII S3p/S4, ablation rows (no log,
#                   off-diagonal, correlation)
#   a11             whole-clip features on
#                   the crop's window grid, with and without session statistics
#                   on the selected windows (needs why and a9-window)
#
# The gain per film needs no new run: after seedvii-pair and
# port-pair, read it with scripts/read.py clip-gain (listed under those stages).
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

frozen () { sed -n "s/^$1 hp_pos: *\([0-9]*\).*/\1/p" scripts/frozen.md; }

case "$STAGE" in
features)
  need SEEDVII; need FACED; need EMOEEGMC
  xsv de de800lds; xsv cov cov800lds
  "$PY" -I scripts/convert.py faced --src "$FACED/Processed_data" --out "$FEAT/port-faced"
  "$PY" -I scripts/convert.py emoeegmc --src "$EMOEEGMC/derivatives" --out "$FEAT/port-emoeegmc" \
    --pattern "sub-*/ses-vid/**/*_reorder.npy"
  for ds in faced emoeegmc; do
    "$PY" scripts/extract.py de  --data-dir "$FEAT/port-$ds" --out-dir "$FEAT/port-$ds-de"  --lds
    "$PY" scripts/extract.py cov --data-dir "$FEAT/port-$ds" --out-dir "$FEAT/port-$ds-cov" --lds
  done ;;

seedvii-main)
  sv de800lds  win800lds "${MAET[@]}" --cells S3 --seeds 0,1,2
  sv cov800lds cov_grid  "${MAET[@]}" --cells S3 --seeds 0,1,2
  echo "read: $PY scripts/read.py select results/win800lds results/cov_grid --cell S3 --hp-grid paper" ;;

seedvii-pair)
  sv de800lds  kdg_base "${MAET[@]}" --cells S3p,S4 --seeds 0,1,2 --hp-positions 9
  sv cov800lds covg     "${MAET[@]}" --cells S3p,S4 --seeds 0,1,2 --hp-positions 9
  echo "read: $PY scripts/read.py arm results/kdg_base results/covg --cell S4  (and S3p)"
  echo "      $PY scripts/read.py gap results/covg --against results/kdg_base"
  echo "      $PY scripts/read.py gap-metric results/kdg_base results/covg --n-classes 7 --metric balanced"
  echo "      $PY scripts/read.py clip-gain results/kdg_base results/covg --dataset seedvii   (gain per film)"
  echo "      $PY scripts/read.py pair results/kdg_base results/covg results/readings/gap_seedvii.json" ;;

port-loso|port-pair)
  for ds in faced emoeegmc; do
    C=(--dataset "$ds" "${MAET[@]}" --seeds 0,1,2)
    if [ "$STAGE" = port-loso ]; then
      cells=(--cells S3); tag=loso
    else
      hp=$(frozen "$ds"); [ -n "$hp" ] || { echo "no '$ds hp_pos:' in scripts/frozen.md"; exit 1; }
      cells=(--cells S3p,S4 --hp-positions "$hp"); tag=pair
    fi
    for rep in de cov; do
      "$PY" -m seedvii.runner --data-dir "$FEAT/port-$ds-$rep" --feature "${rep}800lds" \
        "${C[@]}" "${cells[@]}" --workers-per-gpu "$W" --out "results/port/$ds/${rep}_$tag" \
        || echo "FAILED $ds ${rep}_$tag"
    done
  done
  echo "read: $PY scripts/read.py select results/port/<ds>/de_loso results/port/<ds>/cov_loso --cell S3"
  echo "      $PY scripts/read.py gap results/port/<ds>/cov_pair --against results/port/<ds>/de_pair --n-classes <k>"
  echo "      $PY scripts/read.py clip-gain results/port/<ds>/de_pair results/port/<ds>/cov_pair --dataset <ds>   (gain per film)"
  echo "      $PY scripts/read.py pair results/port/<ds>/de_pair results/port/<ds>/cov_pair results/readings/gap_<ds>.json" ;;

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
  echo "read: $PY scripts/read.py ablation --cell S3 --seeds 0,1,2" ;;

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
  #   $PY scripts/read.py select results/a6/gcnca_de_s3 --cell S3
  if [ -n "${GCNCA_HP:-}" ]; then
    sv de800lds  a6/gcnca_de_pair  "${G[@]}" --cells S3p,S4 --hp-positions "$GCNCA_HP"
    sv cov800lds a6/gcnca_cov_pair "${G[@]}" --cells S3p,S4 --hp-positions "$GCNCA_HP"
  else
    echo "GCNCA S3p/S4 skipped: set GCNCA_HP to the position read.py select reports and rerun"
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
  echo "read: $PY scripts/read.py select <de_dir> <cov_dir> --cell S3   (each pair above)" ;;

channel-drop)
  need SEEDVII
  for pair in "frontal nof" "temporal not" "frontal,temporal noft"; do
    set -- $pair
    xsv de  "de800${2}lds"  --drop "$1" --montage "$LOCS"
    xsv cov "cov800${2}lds" --drop "$1" --montage "$LOCS"
    sv "de800${2}lds"  "de_$2"  "${MAET[@]}" --cells S3 --hp-positions 9 --seeds 0
    sv "cov800${2}lds" "cov_$2" "${MAET[@]}" --cells S3 --hp-positions 9 --seeds 0
  done
  echo "read: $PY scripts/read.py arm results/de_nof results/cov_nof --cell S3  (and not, noft)" ;;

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
  echo "read: $PY scripts/read.py a8 results/a8/seedvii/de_l30 results/a8/seedvii/cov_l30 \\"
  echo "        results/base9 results/cov9 --hp 64,3e-05,0.0001 --upper 4.22" ;;

profile)
  need SEEDVII
  "$PY" scripts/read.py profile --data-dir "$SEEDVII" --name seedvii --out results/readings/profile_seedvii.json
  for ds in faced emoeegmc; do
    "$PY" scripts/read.py profile --data-dir "$FEAT/port-$ds" --name "$ds" --out "results/readings/profile_$ds.json"
  done ;;

a9-norm)
  for norm in per_session_trainclips:n1 fit_train:n2; do
    n="${norm%%:*}"; tag="${norm#*:}"
    sv de800lds  "a9/seedvii/de_pair_$tag"  "${MAET[@]/per_session/$n}" --cells S3p,S4 --seeds 0,1,2 --hp-positions 9
    sv cov800lds "a9/seedvii/cov_pair_$tag" "${MAET[@]/per_session/$n}" --cells S3p,S4 --seeds 0,1,2 --hp-positions 9
  done
  for ds in faced emoeegmc; do
    hp=$(frozen "$ds"); [ -n "$hp" ] || { echo "no '$ds hp_pos:' in scripts/frozen.md"; exit 1; }
    for rep in de cov; do
      "$PY" -m seedvii.runner --data-dir "$FEAT/port-$ds-$rep" --feature "${rep}800lds" \
        --dataset "$ds" "${MAET[@]/per_session/per_session_trainclips}" --seeds 0,1,2 \
        --cells S3p,S4 --hp-positions "$hp" --workers-per-gpu "$W" \
        --out "results/a9/$ds/${rep}_pair_n1" || echo "FAILED $ds ${rep}_pair_n1"
    done
  done
  echo "read: $PY scripts/read.py a9-norm <ds> n1 out.json results/a9/<ds>/de_pair_n1 results/a9/<ds>/cov_pair_n1 <DE pair> <cov pair>"
  echo "      $PY scripts/read.py gap results/a9/<ds>/cov_pair_n1 --against results/a9/<ds>/de_pair_n1 --n-classes <k>"
  echo "      $PY scripts/read.py clip-gain results/a9/<ds>/de_pair_n1 results/a9/<ds>/cov_pair_n1 --dataset <ds>" ;;

a9-corr)
  need SEEDVII
  xsv cov cov800corrlds --variant corr
  sv cov800corrlds a9/seedvii/cov_corr "${MAET[@]}" --cells S3 --hp-positions 9 --seeds 0,1,2
  for ds in faced emoeegmc; do
    hp=$(frozen "$ds"); d="$FEAT/port-$ds-cov-corr"
    [ -f "$d/FEATURE" ] || "$PY" scripts/extract.py cov --data-dir "$FEAT/port-$ds" --out-dir "$d" --lds --variant corr
    "$PY" -m seedvii.runner --data-dir "$d" --feature "$(cat "$d/FEATURE")" --dataset "$ds" \
      "${MAET[@]}" --cells S3 --hp-positions "$hp" --seeds 0,1,2 --workers-per-gpu "$W" \
      --out "results/a9/$ds/cov_corr" || echo "FAILED $ds cov_corr"
  done
  echo "read: $PY scripts/read.py arm results/base9 results/a9/seedvii/cov_corr --cell S3  (and against cov9)" ;;

a9-window)
  for sel in all:last7 last7:last7 spread7:last7; do
    for rep in de cov; do
      sv "${rep}800lds" "a9/seedvii/${rep}_win_${sel/:/-}" "${MAET[@]}" --cells S3 \
        --hp-positions 9 --seeds 0,1,2 --window-select "$sel"
    done
  done
  echo "read: $PY scripts/read.py arm results/a9/seedvii/de_win_<sel> results/a9/seedvii/cov_win_<sel> --cell S3" ;;

a10)
  need SEEDVII
  xsv cov cov800offdiaglds --variant offdiag
  xsv cov cov800nologlds   --variant nolog
  xsv cov cov800corrlds    --variant corr
  for tag in nolog offdiag corr; do
    sv "cov800${tag}lds" "a10/seedvii/cov_pair_$tag" "${MAET[@]}" --cells S3p,S4 --seeds 0,1,2 --hp-positions 9
  done
  echo "read: $PY scripts/read.py a10 results/a10/seedvii/cov_pair_<row> results/readings/a10_<row>.json  (after seedvii-pair)" ;;

a11)
  need SEEDVII
  xsv de  de800g30lds  --align-last 30
  xsv cov cov800g30lds --align-last 30
  for row in B:per_session D:per_session_selected; do
    tag="${row%%:*}"; norm="${row#*:}"
    for rep in de cov; do
      sv "${rep}800g30lds" "a11/seedvii/${rep}_$tag" "${MAET[@]/per_session/$norm}" --cells S3 \
        --hp-positions 9 --seeds 0,1,2 --window-select last7:last7
    done
  done
  echo "read: $PY scripts/read.py a11 results/readings/a11.json  (rows A and C from the why and a9-window stages)"
  echo "      $PY scripts/read.py a8 results/a11/seedvii/de_<B|D> results/a11/seedvii/cov_<B|D> \\"
  echo "        results/base9 results/cov9 --hp 64,3e-05,0.0001 --json results/readings/a11_<B|D>_vs_ref.json" ;;

*) echo "unknown stage $STAGE"; exit 1 ;;
esac
