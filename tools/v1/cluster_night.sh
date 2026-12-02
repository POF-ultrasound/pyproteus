#!/usr/bin/env bash
# Overnight GPU run of the v1 cases on two GPUs (one lane per GPU, cases in sequence per lane).
#
#   bash tools/v1/cluster_night.sh start     # detaches; you can close the terminal / laptop
#   bash tools/v1/cluster_night.sh status    # progress and results so far
#   bash tools/v1/cluster_night.sh stop      # kill both lanes (a later `start` resumes, finished frames are skipped)
#
# Settings through environment variables (defaults in brackets):
#   BUNDLES  folder with bundle_<case>/ copied from the Mac        [$HOME/v1]
#   OUT      where logs and run folders go                        [$HOME/v1_night]
#   GPUS     the two device indices                                [1 2]
#   CPUS_A / CPUS_B   CPU lists pinned to lane 1 / lane 2 (16 each) [0-15 / 16-31]
#   LANE_A / LANE_B   the cases of each lane, in order
#
# Per ci case: GPU run with gridded receive (= MATLAB/CPU rounding) compared with the Mac CPU run (<= 1e-5)
# and MATLAB (<= 1e-3); GPU run with exact receive (the GPU default, D-31) compared with MATLAB (info).
# Per *_full case: one exact-receive GPU run (no reference RF exists), timing only.
# Each step logs to $OUT/<case>/ and one line to $OUT/summary.txt; a failing step does not stop the lane.

set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUNDLES="${BUNDLES:-$HOME/v1}"
OUT="${OUT:-$HOME/v1_night}"
read -r GPU_A GPU_B <<<"${GPUS:-1 2}"
CPUS_A="${CPUS_A:-0-15}"
CPUS_B="${CPUS_B:-16-31}"
LANE_A="${LANE_A:-renal_ci pipe_ci renal_full}"
LANE_B="${LANE_B:-brain_ci brain_full pipe_full}"
SEED=7

summary() { echo "$(date +%H:%M:%S) $*" >>"$OUT/summary.txt"; }

timed() {  # timed <label> <logfile> <cmd...>: run, log, one summary line with seconds and status
  local label="$1" log="$2"; shift 2
  local t0=$SECONDS
  "$@" >"$log" 2>&1
  local rc=$?
  summary "$label: $([ $rc -eq 0 ] && echo ok || echo "FAIL($rc)") $((SECONDS - t0)) s"
  return $rc
}

compare() {  # compare <label> <A> <B> <limit> <log>
  local out
  out=$(python "$REPO/tools/v1/compare_rf.py" "$2" "$3" --limit "$4" 2>&1 | tee "$5" | grep -E "max|PASS|FAIL" | tr '\n' ' ')
  summary "$1: $out"
}

run_case() {  # run_case <case> <gpu> <cpus>
  local case="$1" gpu="$2" cpus="$3"
  local b="$BUNDLES/bundle_$case" o="$OUT/$case"
  mkdir -p "$o"
  if [ ! -d "$b" ]; then summary "$case: bundle $b missing, skipped"; return; fi
  cd "$b" || return
  export PYPROTEUS_GEOMETRIES_PATH="$b/geometries"
  export PYPROTEUS_KWAVE_BINARY="$REPO/tools/m3/bin"
  local run=(taskset -c "$cpus" python -m pyproteus run settings_gpu.toml --ground-truth ground_truth.h5
             --geometries-path geometries --devices "$gpu" --seed "$SEED")
  summary "$case: start on GPU $gpu, CPUs $cpus"
  timed "$case estimate" "$o/estimate.log" python -m pyproteus estimate settings_gpu.toml --ground-truth ground_truth.h5 --no-time
  case "$case" in
    *_full)
      timed "$case gpu exact" "$o/run_exact.log" "${run[@]}" --out "$o/run_gpu_exact"
      ;;
    *)
      timed "$case gpu gridded" "$o/run_gridded.log" "${run[@]}" --gridded-receive --out "$o/run_gpu_gridded" &&
        {
          compare "$case gridded vs Mac CPU (<=1e-5)" reference/pyproteus_cpu "$o/run_gpu_gridded" 1e-5 "$o/cmp_gridded_cpu.txt"
          compare "$case gridded vs MATLAB (<=1e-3)" reference/matlab "$o/run_gpu_gridded" 1e-3 "$o/cmp_gridded_matlab.txt"
        }
      timed "$case gpu exact" "$o/run_exact.log" "${run[@]}" --out "$o/run_gpu_exact" &&
        compare "$case exact vs MATLAB (info, <=1e-3)" reference/matlab "$o/run_gpu_exact" 1e-3 "$o/cmp_exact_matlab.txt"
      ;;
  esac
  [ -f "$o/run_gpu_exact/timing.json" ] && cp "$o/run_gpu_exact/timing.json" "$o/timing_exact.json"
  [ -f "$o/run_gpu_gridded/timing.json" ] && cp "$o/run_gpu_gridded/timing.json" "$o/timing_gridded.json"
  summary "$case: done"
}

lane() {  # lane <gpu> <cpus> <cases...>
  local gpu="$1" cpus="$2"; shift 2
  for c in "$@"; do run_case "$c" "$gpu" "$cpus"; done
}

case "${1:-}" in
  start)
    mkdir -p "$OUT"
    [ -f "$OUT/pids" ] && { echo "already started (pids in $OUT/pids); use status or stop"; exit 1; }
    if command -v setsid >/dev/null; then
      nohup setsid bash "$0" _worker >"$OUT/night.log" 2>&1 &
    else
      nohup bash "$0" _worker >"$OUT/night.log" 2>&1 &
    fi
    echo "$!" >"$OUT/pids"
    echo "started (pid $!). Close the terminal if you like."
    echo "  progress: bash $0 status      log: $OUT/night.log"
    ;;
  _worker)
    mkdir -p "$OUT"
    summary "night start: lane GPU $GPU_A: $LANE_A | lane GPU $GPU_B: $LANE_B"
    # shellcheck disable=SC2086
    lane "$GPU_A" "$CPUS_A" $LANE_A &
    # shellcheck disable=SC2086
    lane "$GPU_B" "$CPUS_B" $LANE_B &
    wait
    summary "night finished"
    (cd "$OUT" && tar czf results_cluster.tgz summary.txt night.log ./*/*.log ./*/*.txt ./*/timing_*.json 2>/dev/null)
    summary "results: $OUT/results_cluster.tgz"
    rm -f "$OUT/pids"
    ;;
  status)
    cat "$OUT/summary.txt" 2>/dev/null || echo "no summary yet"
    echo "---"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
    ;;
  stop)
    if [ -f "$OUT/pids" ]; then
      pid=$(cat "$OUT/pids")
      kill -- "-$(ps -o pgid= "$pid" | tr -d ' ')" 2>/dev/null
      pkill -f "pyproteus run settings_gpu" ; pkill -f kspaceFirstOrder
      rm -f "$OUT/pids"; echo stopped
    else echo "not running"; fi
    ;;
  *)
    echo "usage: bash $0 start|status|stop"; exit 2 ;;
esac
