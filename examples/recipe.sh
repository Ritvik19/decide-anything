#!/usr/bin/env bash
# A multi-stage recipe on one GPU, from a folder holding stage1.yaml, final.yaml and eval.yaml:
#
#   bash examples/recipe.sh configs/qwen3.5-4b runs/qwen3.5-4b              # Qwen3.5-4B, full fine-tuning (~45 h)
#   bash examples/recipe.sh configs/qwen3.8-27b-lora runs/qwen3.8-27b-lora  # Qwen3.8-27B, LoRA
#
#   1. main pass               stage1.yaml                  -> RUN/stage1/model, with its optimizer state
#   2. final phase per seed    final.yaml, from step 1      -> RUN/final-s1/model, RUN/final-s2/model, ...
#   3. average them            average                      -> RUN/final, uncalibrated
#   4. calibrate the average   eval.yaml's data.calib       -> temperatures written into RUN/final
#   5. LoRA only: merge        merge                        -> RUN/final-merged, a full model: the one that ships
#   6. evaluate                eval.yaml's data.eval        -> RUN/final-eval/metrics.json and predictions/
#
# Run from the repository root. A step that finished leaves a .done file and is skipped when the script runs again; a
# step that failed starts over. Everything is logged to RUN/recipe.log.
#   PY       the Python to run (default: python)
#   SEEDS    the final phase's seeds (default: "1 2 3")
#   EXTRA    "key=value ..." added to every train, calibrate and eval call before the script's own settings, such as
#            a short smoke run: EXTRA="data.max_rows=200 train.max_steps=5 eval.limit=50". No spaces inside a value.
set -euo pipefail
CFG=${1:?usage: bash examples/recipe.sh CONFIG_DIR RUN_DIR}
R=${2:?usage: bash examples/recipe.sh CONFIG_DIR RUN_DIR}
PY=${PY:-python}
SEEDS=${SEEDS:-1 2 3}
read -r -a EX <<< "${EXTRA:-}"  # used as ${EX[@]+"${EX[@]}"}: bash 3.2 rejects an empty "${EX[@]}" under set -u
for f in stage1 final eval; do [[ -f $CFG/$f.yaml ]] || { echo "$CFG/$f.yaml is missing"; exit 1; }; done
mkdir -p "$R"
exec > >(tee -a "$R/recipe.log") 2>&1

cli() { "$PY" -m decide_anything "$@"; }
finished() { [[ -f $R/$1/.done ]] && echo "skip $1 (done)"; }
begin() { echo "=== $1 $(date -u +%Y-%m-%dT%H:%MZ)"; }

if ! finished stage1; then
  begin stage1
  cli train "$CFG/stage1.yaml" ${EX[@]+"${EX[@]}"} output_dir="$R/stage1"
  touch "$R/stage1/.done"
fi

FINALS=()
for seed in $SEEDS; do
  FINALS+=("$R/final-s$seed/model")
  finished "final-s$seed" && continue
  begin "final-s$seed"
  cli train "$CFG/final.yaml" ${EX[@]+"${EX[@]}"} model.name="$R/stage1/model" \
    train.load_optimizer="$R/stage1/model" train.seed="$seed" output_dir="$R/final-s$seed"
  touch "$R/final-s$seed/.done"
done

if ! finished final; then
  begin average
  cli average "${FINALS[@]}" --out "$R/final"
  touch "$R/final/.done"
fi

if ! finished final-calib; then
  begin calibrate
  cli calibrate "$CFG/eval.yaml" ${EX[@]+"${EX[@]}"} model.name="$R/final" output_dir="$R/final-calib"
  touch "$R/final-calib/.done"
fi

SHIP=$R/final
if grep -q '"lora"' "$R/final/decision_config.json"; then
  SHIP=$R/final-merged
  if ! finished final-merged; then
    begin merge
    cli merge "$R/final" "$SHIP"
    touch "$SHIP/.done"
  fi
fi

if ! finished final-eval; then
  begin evaluate
  cli eval "$CFG/eval.yaml" ${EX[@]+"${EX[@]}"} model.name="$SHIP" output_dir="$R/final-eval"
  touch "$R/final-eval/.done"
fi
echo "=== done $(date -u +%Y-%m-%dT%H:%MZ): $SHIP"
