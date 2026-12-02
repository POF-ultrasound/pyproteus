# Cluster runs: GPU proof-test with real cases, then the paper figures

For a node with 3 × RTX 24 GB; per run: 1 GPU (or 2), ≤ 16 CPUs per GPU. **No MATLAB on the cluster**:
everything MATLAB is prepared on the Mac and shipped as a bundle; the cluster only runs pyproteus.
Commands assume you are already on the node, in the `pyproteus` conda env (CuPy there).

## 0. Once per checkout (≈ 5 min)
```bash
git clone https://github.com/POF-ultrasound/pyproteus.git && cd pyproteus     # or: cd pyproteus && git pull
git fetch origin && git checkout claude/real-data-712d5e                      # until PR #63 is merged, then main
conda activate pyproteus && pip install -e ".[flow]"          # [flow] = meshio, needed by the smoke test's synthetic VTU
sh tools/m3/setup_linux_libs.sh                                                # k-Wave Linux libraries (B-188), once
export PYPROTEUS_KWAVE_BINARY=$PWD/tools/m3/bin     # the wrappers (OMP + CUDA); in every shell that runs `pyproteus run`
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv     # 3 GPUs; driver must be >= 580 (CUDA k-Wave binary)
python -c "import os,cupy; print(len(os.sched_getaffinity(0)),'CPUs visible,',cupy.cuda.runtime.getDeviceCount(),'GPUs')"
```
The CPU count printed is what pyproteus uses (`cores // workers` threads per worker). If it shows the
whole node instead of your 16 per GPU, pin the process: `taskset -c 0-15 pyproteus run ...` (one GPU) or
`taskset -c 0-31 ...` (two GPUs, two workers → 16 threads each).

Smoke test (5 min, covers the GPU, workers, resume): `python tools/validate_install.py --gpu on --workers 2`.

## 1. GPU proof-test on the real ci cases (renal, brain, pipe)
Goal: the same case the Mac ran against MATLAB, now on the GPU. Two checks per case: GPU vs MATLAB
(≤ 1e-3 × max, D-24) and GPU vs the Mac CPU run (≤ 1e-5 × max, k-Wave class).

**On the Mac** (once; the renal bundle already exists at `/tmp/v1work/bundle_renal_ci` after the runs of PR #63):
```bash
cd <repo> && export PYPROTEUS_GEOMETRIES_PATH=~/Repos/TWENTE/Ultrasound/pyproteus-geometries
for c in renal_ci brain_ci pipe_ci; do
  python tools/v1/bundle.py /tmp/v1work/$c /tmp/v1work/bundle_$c     # settings_cpu/gpu.toml, ground_truth.h5, STL, reference RF
done
rsync -a /tmp/v1work/bundle_renal_ci /tmp/v1work/bundle_brain_ci /tmp/v1work/bundle_pipe_ci <user>@<cluster>:~/v1/
```
(The pipe case also needs `/tmp/v1work/geometries/pipe/pipe.stl`; `bundle.py` takes it from `<work>/geometries`.)

**On the node**, per case (shown for `renal_ci`; same for `brain_ci`, `pipe_ci`):
```bash
cd ~/v1/bundle_renal_ci && export PYPROTEUS_GEOMETRIES_PATH=$PWD/geometries
pyproteus estimate settings_gpu.toml --ground-truth ground_truth.h5 --no-time       # RAM and GPU memory per worker

# one GPU (exact receive distances: the GPU default, D-31)
pyproteus run settings_gpu.toml --ground-truth ground_truth.h5 --geometries-path geometries \
    --devices 0 --seed 7 --out run_gpu_exact
# same run with gridded receive distances = what the Mac CPU and MATLAB do
pyproteus run settings_gpu.toml --ground-truth ground_truth.h5 --geometries-path geometries \
    --devices 0 --gridded-receive --seed 7 --out run_gpu_gridded

python ~/pyproteus/tools/v1/compare_rf.py reference/pyproteus_cpu run_gpu_gridded --limit 1e-5   # GPU vs Mac CPU
python ~/pyproteus/tools/v1/compare_rf.py reference/matlab        run_gpu_gridded --limit 1e-3   # GPU vs MATLAB
python ~/pyproteus/tools/v1/compare_rf.py reference/matlab        run_gpu_exact   --limit 1e-3   # exact receive vs MATLAB (informative)
```
Two GPUs on one case (frames split, one worker per GPU, 16 threads each):
```bash
taskset -c 0-31 pyproteus run settings_gpu.toml --ground-truth ground_truth.h5 --geometries-path geometries \
    --devices 0,1 --gridded-receive --seed 7 --out run_gpu2
python ~/pyproteus/tools/v1/compare_rf.py run_gpu_gridded run_gpu2 --limit 1e-5               # 1 vs 2 GPUs
```
The three cases are independent: with 3 GPUs run them side by side, one per device (`CUDA_VISIBLE_DEVICES=1 pyproteus run ... --devices 0`
inside a second shell sees its GPU as device 0; or just use `--devices 1`, `--devices 2`).

`--seed 7` is the medium's random seed of every v1 case (the CLI default 0 draws another tissue and the RF differs by ~4 %, as expected). Pass: every `compare_rf.py` prints `PASS`. Timings: `<run>/timing.json`. Send back:
```bash
cd ~/v1 && tar czf results_cluster_ci.tgz bundle_*/run_*/timing.json bundle_*/run_*/run.log bundle_*/cmp_*.txt 2>/dev/null
```
(redirect each `compare_rf.py` to `cmp_<name>.txt` with `| tee`). Expect: Mac CPU takes 4–30 min per case (renal 8, brain 29, pipe 3 with MATLAB); the GPU should be several times faster.

### Overnight on two GPUs, one command
`tools/v1/cluster_night.sh` runs everything of this section and of section 2 as two lanes (one GPU each, cases in
sequence, detached): lane 1 = `renal_ci pipe_ci renal_full`, lane 2 = `brain_ci brain_full pipe_full`.
```bash
conda activate pyproteus && cd ~/pyproteus && git pull
export PYPROTEUS_KWAVE_BINARY=$PWD/tools/m3/bin
GPUS="1 2" CPUS_A=0-15 CPUS_B=16-31 BUNDLES=~/v1 OUT=~/v1_night bash tools/v1/cluster_night.sh start   # then close the terminal
bash tools/v1/cluster_night.sh status       # any time: summary lines (ok/FAIL, seconds, comparison numbers) + GPU use
bash tools/v1/cluster_night.sh stop         # kill it; `start` again resumes (finished frames are skipped)
```
Results: `~/v1_night/summary.txt` and, when both lanes finish, `~/v1_night/results_cluster.tgz` (logs, comparisons, `timing_*.json`).
Use the same `GPUS`/`OUT` for `status`/`stop`. A failing step is logged and the lane carries on.

## 2. Larger cases (`*_full`: 96/128 elements, PPW 6, 10 frames, 100–500 bubbles)
Not run anywhere yet; they are what to launch to see real GPU gains. MATLAB reference for them would take many hours
on the Mac and is optional (`python tools/v1/run_case.py renal_full /tmp/v1work`, overnight); without it the check is GPU vs a
cluster CPU run (hours–days at 16 CPUs; skip if only timing matters).

**On the Mac** (settings + MATLAB ground truth only, minutes), then bundle and copy:
```bash
for c in renal_full brain_full pipe_full; do
  python tools/v1/run_case.py $c /tmp/v1work --prepare-only
  python tools/v1/bundle.py /tmp/v1work/$c /tmp/v1work/bundle_$c
done
rsync -a /tmp/v1work/bundle_*_full <user>@<cluster>:~/v1/
```
**On the node:** first `estimate` (grid, host RAM, GPU memory; must fit 24 GB, `108 B/grid point` plus the sensor data),
then one case per GPU, in the background so you can log out of the terminal:
```bash
cd ~/v1/bundle_renal_full && export PYPROTEUS_GEOMETRIES_PATH=$PWD/geometries
pyproteus estimate settings_gpu.toml --ground-truth ground_truth.h5 --no-time
nohup pyproteus run settings_gpu.toml --ground-truth ground_truth.h5 --geometries-path geometries \
    --devices 0 --seed 7 --out run_gpu > run_gpu.out 2>&1 &
tail -f run_gpu.out                                            # per-frame progress; a killed run resumes with the same command
```
Same in `bundle_brain_full` with `--devices 1` and `bundle_pipe_full` with `--devices 2`. Optional CPU reference on the
same node (3DC, 16 CPUs): `taskset -c 0-15 pyproteus run settings_cpu.toml ... --seed 7 --out run_cpu`, then
`compare_rf.py run_cpu run_gpu_gridded` after a gridded GPU run (or `--exact-receive` on the CPU run).

## 3. Paper figures (wave 2; scripts not written yet)
Priority (developer, 2026-12-02): **Part I Fig. 10 and Fig. 7** first, then **Part II Fig. 4** and **Part I Fig. 11 (brain)**;
details in `docs/dev/v1-paper-figure.md`. Their scripts and exact commands come with the wave-2 PRs; the resource plan:
- Fig. 7: one bubble, seconds, any node, no GPU.
- Fig. 10: 6 simulations (hybrid and full × inhomogeneity 0, 2, 5 %) of a 1024×432×270 grid (~120 M points, ~13 GB of GPU memory plus
  sensor data): one per GPU, 3 at a time, so two waves; budget a few hours per simulation (estimate with `pyproteus estimate` first).
- Part II Fig. 4 and Part I Fig. 11 (brain): small grids; one GPU each.
