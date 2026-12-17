#!/usr/bin/env bash
set -u
root=/home/hongjie/workspace/planning_v2/homeplan_agent_mvp
study="$root/research/continuity-eval-20261202"
variant="$1"
tree="$root"
if [[ "$variant" == "patched" ]]; then tree="$study/source-patched"; fi
cd "$tree" || exit 2
export PYTHONPATH=. PYTHONHASHSEED=20261202 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HOMEPLAN_EVAL_DOTENV="$root/.env"
python=/home/hongjie/.conda/envs/planning/bin/python
previous="$root/research/formal-eval-20261202/benchmark-probe.py"
log="$study/logs/$variant-FloorPlan9-containment-replay"
date -Iseconds > "$log.start"
timeout -k 20 480 xvfb-run -a --server-num=260 "$python" -u -c 'import os, random, runpy, sys; import numpy as np; from dotenv import load_dotenv; load_dotenv(os.environ["HOMEPLAN_EVAL_DOTENV"]); random.seed(20261202); np.random.seed(20261202); sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name="__main__")' "$previous" interaction --policy approve --scene FloorPlan9 --output "$study/runs/$variant-FloorPlan9-containment-replay" > "$log.log" 2>&1
exit_code="$?"
printf '%s\n' "$exit_code" > "$log.exit"
date -Iseconds > "$log.end"
