#!/usr/bin/env bash
set -u
repo=/home/hongjie/workspace/planning_v2/homeplan_agent_mvp
study="$repo/research/cooking-memory-replay-20261202"
old="$repo/research/sparse-kitchen-20261202/runs/FloorPlan1-42-plate-assisted/cooking-memory.json"
python=/home/hongjie/.conda/envs/planning/bin/python
cd "$repo" || exit 2
mkdir -p "$study/logs" "$study/runs"
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=20261202
sha256sum "$old" > "$study/source-profile-sha256.txt"
run() {
    label="$1"
    display="$2"
    shift 2
    timeout -k 15 660 xvfb-run -a --server-num="$display" "$python" -u "$study/memory_live.py" --scene FloorPlan1 --seed 42 --level plate-auto --output "$study/runs/$label" "$@" > "$study/logs/$label.log" 2>&1
    echo "$?" > "$study/logs/$label.exit"
}
run fresh 680 &
a="$!"
run retained 681 --previous-memory "$old" &
b="$!"
wait "$a" "$b"
echo done > "$study/complete"
