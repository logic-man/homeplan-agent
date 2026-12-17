#!/usr/bin/env bash
set -u
project=/home/hongjie/workspace/planning_v2/homeplan_agent_mvp
study="$project/research/formal-eval-20261202"
cd "$project" || exit 1
export PYTHONPATH=. PYTHONHASHSEED=20261202 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python=/home/hongjie/.conda/envs/planning/bin/python
mkdir -p "$study"/{logs,runs}
function trial() {
    local id="$1" display="$2"
    shift 2
    date -Iseconds > "$study/logs/$id.start"
    timeout -k 20 720 xvfb-run -a --server-num="$display" "$python" -u "$study/seeded.py" "$@" > "$study/logs/$id.log" 2>&1
    printf '%s\n' "$?" > "$study/logs/$id.exit"
    date -Iseconds > "$study/logs/$id.end"
}
function group_a() {
    number="$1"
    scene="FloorPlan$number"
    trial "A-$scene-continuous" "$((160 + number))" tests/live_household_capabilities.py --scenario continuous --scene "$scene" --output "$study/runs/A-$scene-continuous"
    trial "A-$scene-mismatch" "$((160 + number))" tests/live_household_capabilities.py --scenario mismatch --scene "$scene" --output "$study/runs/A-$scene-mismatch"
}
function group_c() {
    scene="FloorPlan$1"
    trial "C-$scene-lifecycle" "$((190 + 1))" tests/live_preference_lifecycle.py --scene "$scene" --output "$study/runs/C-$scene-lifecycle"
}
case "${1:-}" in
  A) group_a "$2";;
  C) group_c "$2";;
  B) kind="$3"; scene="FloorPlan$2"; trial "BX-$scene-$kind" "$((210 + $2))" "$study/benchmark-probe.py" interaction --scene "$scene" --policy "$kind" --output "$study/runs/BX-$scene-$kind";;
  D) scene="FloorPlan$2"; trial "DX-$scene-checkpoint" "$((230 + $2))" "$study/benchmark-probe.py" checkpoint --scene "$scene" --output "$study/runs/DX-$scene-checkpoint";;
esac
