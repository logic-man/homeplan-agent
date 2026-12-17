#!/usr/bin/env bash
set -u
root=/home/hongjie/workspace/planning_v2/homeplan_agent_mvp
study="$root/research/continuity-eval-20261202"
python=/home/hongjie/.conda/envs/planning/bin/python
mode="$1"
scene="$2"
edition="${3:-main}"
source="$root"
if [[ "$edition" == "patched" ]]; then source="$study/source-patched"; fi
cd "$source" || exit 2
export PYTHONPATH=. PYTHONHASHSEED=20261202 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
# Read the already configured credential in the provider process.
export HOMEPLAN_EVAL_DOTENV="$root/.env"
trial="$study/runs/$edition-$scene-$mode"
log="$study/logs/$edition-$scene-$mode"
extra=()
if [[ "$mode" == "profile-no-rule" ]]; then extra=(--profile "$study/runs/$edition-$scene-register/memory.json"); fi
date -Iseconds > "$log.start"
timeout -k 20 660 xvfb-run -a --server-num=240 "$python" -u "$study/continuity_live_selective.py" "$mode" --scene "$scene" --output "$trial" "${extra[@]}" > "$log.log" 2>&1
exit_code="$?"
printf '%s\n' "$exit_code" > "$log.exit"
date -Iseconds > "$log.end"
exit "$exit_code"
