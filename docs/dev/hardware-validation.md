# Hardware validation (M5 piece D)

One script, `tools/validate_install.py`, checks an install on any machine: it reports the platform and the
k-Wave binary, then runs a small case through the real command line (about 2 minutes on a laptop CPU) and
compares the RF with a stored reference. Nothing is downloaded by the script itself (k-wave-python fetches
its k-Wave binaries on first use on Linux and Windows: that is a download of its own, ~100 MB for the CUDA
one; allow it when it asks).

What it runs (each is a row of the report, with the number it measured):

| Step | Check | Limit |
|---|---|---|
| environment | OS, Python, NumPy, CuPy, GPUs, k-Wave binary (starts with `--version`) | the binary starts |
| settings new / validate, estimate | the CLI commands exit 0 | |
| streamlines | synthetic pipe flow (no download) → ground truth equals the stored one | 1e-9 relative |
| run workers=1 | `rf.h5` vs the stored reference RF (another machine, another binary build) | 1e-3 × max (D-13, D-24) |
| run workers=2 | equals the one-worker RF (the k-Wave binary is not repeatable run to run, B-271/B-302) | 1e-5 × max |
| interrupt + resume | `run` killed after 2 frames, `status`, `run` again skips them, RF equals the one-worker RF | 1e-5 × max |
| merge | `run --keep-parts`, `rf.h5` deleted, `merge` → equals the one-worker RF | 1e-5 × max |
| run on CPU, exact receive (GPU only) | `--exact-receive`, the reference of the GPU run | info |
| run on GPU 0 (and all GPUs) | `Solver = "3DG"`, `--devices`, vs the CPU exact-receive RF | 1e-5 × max (D-13: 1e-6 kernel, k-Wave 1e-5) |

The report lands in `--out` (default `pyproteus_validation_<hostname>/`): `validation_report.md`,
`validation_report.json`, `logs/` (stdout and stderr of every command). The large work files are in
`case/` and are not needed. **Send back** `validation_report.md`, `validation_report.json` and `logs/`
(zip commands below), plus the terminal output if the script itself crashed.

Exit code 0 = no step failed. A `skip` is not a failure (no GPU). A `warn` means the interruption test could
not interrupt (the run finished too fast on a very fast machine).

## Install (all platforms)

`<branch>` is `main` once the piece D PR is merged, until then the PR's branch `claude/hardware-validation-d50a3c`.

```bash
git clone https://github.com/POF-ultrasound/pyproteus.git
cd pyproteus
git checkout <branch>
conda env create -f environment.yml
conda activate pyproteus
pip install -e ".[fast,flow]"
```

CUDA machines add CuPy to the same environment (CUDA 12 build; the cluster env already has it):

```bash
pip install cupy-cuda12x
python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount(), cupy.cuda.runtime.getDeviceProperties(0)['name'])"
```

## macOS arm64 (done here, CPU)

```bash
sh tools/tracer_bullet/setup_libs.sh        # once: libraries of the bundled macOS k-Wave binary (or: brew install fftw hdf5 zlib libomp)
python tools/validate_install.py
```

## Windows, CPU (PowerShell, Miniconda prompt)

```powershell
git clone https://github.com/POF-ultrasound/pyproteus.git
cd pyproteus
git checkout <branch>
conda env create -f environment.yml
conda activate pyproteus
pip install -e ".[fast,flow]"
python tools\validate_install.py
Compress-Archive -Path pyproteus_validation_$env:COMPUTERNAME\validation_report.*, pyproteus_validation_$env:COMPUTERNAME\logs -DestinationPath validation_windows_cpu.zip -Force
```

The first run downloads k-wave-python's Windows binary (`kspaceFirstOrder-OMP.exe` and its DLLs). If the
environment step says the binary does not start, send the zip anyway: the message names the missing DLL.

## Windows, CUDA

As Windows CPU, then:

```powershell
pip install cupy-cuda12x
nvidia-smi
python tools\validate_install.py --gpu on
Compress-Archive -Path pyproteus_validation_$env:COMPUTERNAME\validation_report.*, pyproteus_validation_$env:COMPUTERNAME\logs -DestinationPath validation_windows_cuda.zip -Force
```

`--gpu on` makes a missing GPU or a CUDA binary that does not start a failure (the default `auto` skips).
Add the `nvidia-smi` output to the mail.

## Linux, CPU

```bash
git clone https://github.com/POF-ultrasound/pyproteus.git && cd pyproteus
git checkout <branch>
conda env create -f environment.yml && conda activate pyproteus
pip install -e ".[fast,flow]"
sh tools/m3/setup_linux_libs.sh             # once: HDF5/CUDA libraries of k-wave-python's Linux binaries (B-188); the script says in its first row whether the bundled binary starts
python tools/validate_install.py
tar czf validation_linux_cpu.tgz pyproteus_validation_$(hostname)/validation_report.* pyproteus_validation_$(hostname)/logs
```

The script uses `tools/m3/bin` by itself when the bundled binary does not start (the environment row says
which it used). The Linux binaries need glibc ≥ 2.35 (Ubuntu 22.04 or newer).

## Linux, CUDA

```bash
# as Linux CPU (run setup_linux_libs.sh: the CUDA binary needs its CUDA 13 libraries), then
pip install cupy-cuda12x
nvidia-smi
python tools/validate_install.py --gpu on
tar czf validation_linux_cuda.tgz pyproteus_validation_$(hostname)/validation_report.* pyproteus_validation_$(hostname)/logs
```

The CUDA k-Wave binary needs an NVIDIA driver ≥ 580 (CUDA 13 runtime libraries come from
`setup_linux_libs.sh`). With two or more GPUs the report has an extra row with all of them (one worker per GPU).

## Cluster (Quadro RTX 6000, the pyproteus dev env already there)

On a GPU node (interactive; adapt the allocation line to your scheduler):

```bash
srun --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=00:30:00 --pty bash   # or whatever gives you one GPU node
conda activate pyproteus
cd pyproteus && git fetch origin && git checkout <branch> && git pull
pip install -e ".[fast,flow]"
sh tools/m3/setup_linux_libs.sh             # once, if not done in M3
python tools/validate_install.py --gpu on --workers 2
tar czf validation_cluster.tgz pyproteus_validation_$(hostname)/validation_report.* pyproteus_validation_$(hostname)/logs
```

Optionally the real-size check (M3 medium case, CuPy vs CPU 6.2e-7 earlier): `tools/m3/gpu_medium_case.py`
(see its docstring). Not needed for this piece.

## Results (fill in)

| Machine | OS / Python | Date | Result | run w=1 vs reference | w=2 vs 1 / resume / merge | GPU vs CPU | Notes |
|---|---|---|---|---|---|---|---|
| Mac (developer), arm64 CPU | macOS 26.7, Python 3.12.16 | 2026-12-01 | pass | 4.3e-7 × max | 0 / 0 / 0 | n/a | `3DC` needs the D-10 wrapper (B-301) |
| Windows CPU | | | | | | n/a | |
| Windows CUDA | | | | | | | |
| Linux CPU | | | | | | n/a | |
| Linux CUDA | | | | | | | |
| Cluster (RTX 6000) | | | | | | | |

When a row fails: do not edit the script's limits. Send the zip; the failing step's log in `logs/` is the
starting point (B-300..B-309 collect what the validation found).

## Updating the reference

`tools/validation/reference.npz` holds the ground-truth positions and the RF of the 12 frames of the case,
made on the developer's Mac. Rewrite it only when the case or the numerics change on purpose:

```bash
python tools/validate_install.py --update-reference
```
