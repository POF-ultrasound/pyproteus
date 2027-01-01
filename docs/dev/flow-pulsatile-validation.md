# Pulsatile CFD flow → bubbles → RF: validation on a patient SimVascular series

Status 2026-12-16 (branch `m4/simvascular-pulsatile`). The time-varying flow path
(`flow.read_flow_source` → `flow.load_flow` → `flow.generate_trajectories` →
`GroundTruth` → `main_RF` → DAS) on a real, pulsatile, patient-specific SimVascular
result. Until now it was checked only on synthetic Poiseuille/Womersley series and a
one-step svMultiPhysics pipe (B-246).

Scripts: `tools/validation/pulsatile_validation.py` (all numbers below, `--bench` for the
1000 × 200 run in a fresh process), `tools/validation/pulsatile_rf.py` (the RF chain).
Tests: `tests/unit/test_flow_simvascular_pulsatile.py` (synthetic reader tests always;
the `vmr` tests skip without the data). Machine: the developer's Mac (Apple silicon),
CPU, one process.

## Data

Vascular Model Repository **0140_H_CORO_KD** (KDR13): 7-month-old girl, Kawasaki disease
with a thrombosed left anterior descending aneurysm (Grande Gutierrez et al., Int. J.
Cardiol. 2019). Aorta, arch branches and left/right coronaries; rigid wall; svSolver with
a closed-loop coronary LPN (GenBC).

- Results `svresults/0140_H_CORO_KD/0140_H_CORO_KD_3D_RIGID_VTU.zip` (150 MB):
  one `KDR13_rigid.vtu`, 106 315 points, 583 400 linear tets, cm-g-s units, steps
  4000…4950 every 50 (**20 steps = one cycle, stored without its end point**) with
  `velocity_NNNNN`, `pressure_NNNNN`, WSS, traction, time derivative per step.
- Project `svprojects/0140_H_CORO_KD.zip` (217 MB, of which Images/ are most):
  `Meshes/mesh-complete/mesh-surfaces/*.vtp` (inflow, 7 caps, 7 walls),
  `Simulations/Rigid/solver.inp` (dt 0.000603 s), `coronaryModel.txt` (heart cycle
  **0.603 s**), clinical data (cardiac output 1.85 L/min, coronary split 4 %).
- Licence: VMR terms (research and development use, keep the copyright notice, cite
  Wilson et al. 2013, J. Med. Devices 7(4) 040923). Stored under
  `$PYPROTEUS_FLOW_SAMPLES_PATH/vmr_0140_H_CORO_KD` (layout in the script docstring),
  never in the repo. VMR results can be fetched by script
  (`https://www.vascularmodel.com/dataset/dataset-svresults.csv` lists them), which
  B-246 had ruled out.

Placement: `length_scale=0.01`, `pressure_scale=0.1` (velocity follows the length scale).
`periodic=True, period=0.603` (the validation passes it; detection now finds it too, D-43).

## Reader (new, B-333)

VMR ships svPost's one-file multi-step VTU, which `read_flow_source` did not read. Now:
a `.vtu` (or a results folder holding one) with `<name>_<step>` arrays opens as a series;
the appended data stay memory-mapped and each array is decoded on first access.

| | |
|---|---|
| header + points + cells | 0.07 s |
| one step's velocity (2.5 MB) | 7 ms |
| `load_flow` (boundary, detection on 8 steps) | 1.7 s, 8 step loads |

## Checks

| Check | Result |
|---|---|
| Lazy loading | 8 loads in `load_flow`; 27 for 300 bubbles × 61 frames (one cycle at 100 Hz); 72 for 1000 × 200 (3.3 cycles); LRU of 8 steps |
| Memory | peak RSS 1.38 GB after `load_flow`. Split (`--memory`, fresh process): interpreter and imports 0.13 GB, reading the header and mesh arrays +0.12 GB, decoding all 20 steps' velocity + pressure +0.10 GB (68 MB as float64; stored as float64), building the 583 k-tet mesh and point locator +0.71 GB (1.2 kB per tet). The series is not the memory cost, the mesh is |
| Boundary roles from `mesh-surfaces` | `inflow` → inlet (name), 7 `cap_*` → outlet (flux detection), 7 `wall_*` → wall; wall flux 0 (no-slip nodes) |
| Inlet vs outlet flux, each stored step | max imbalance **0.44 %** (step 8, valve closure, 1.4 mL/s); all others < 0.01 % |
| Physiology | mean inflow over the cycle **1.853 L/min** (record: 1.85); coronary share **4.04 %** (record: 4.0); peak inflow 114 mL/s, peak speed 2.03 m/s (systole) |
| Flow reversal | none at the aortic inlet (min inflow +1.4 mL/s); brief backflow at two coronary caps (−0.03, −0.05 mL/s, early systole). B-247's reversed-inflow cap is not exercised by this case |
| Period detection vs known 0.603 s | old rule: 0.5729 s without a warning (B-332: the closing interval lies in flat late diastole). New rule (D-43, closing change vs neighbouring step changes, 0.65× the smaller; extrapolation no opinion): **0.603 s**, no warning |
| Step cap | `max_step` 0.015075 s = ½ × 0.03015 s (stored step), passed to every `rk4_cfl` call (spy). A slow bubble at 10 Hz output reaches it: twice the largest gap between its RHS times, a lower bound of its accepted steps, equals the cap. That no step exceeds the cap rests on `rk4_cfl`'s `max_step` contract (unit-tested there) |
| Linear vs cubic time interpolation | 300 bubbles, same seeds, up to the first re-entry (median 0.1 s, path 28.5 mm): end-point distance median **0.89 mm = 3.3 %** of the path, p95 31 %, max 36 mm (another branch). The 30 ms sampling under-resolves systole (40–58 % velocity change between stored steps): B-334 |
| Re-entry | 1000 × 200: 6047 re-entries, 979 of 1000 bubbles re-entered at least once (most bubbles leave the short aortic segment within a cycle), 0 frozen, 0 failed. Injection at the inflow face, flux-weighted (D-35); the injected positions were not checked separately here |
| Wall contacts | 1000 × 200: 98 contacts on 45 bubbles (slide), 0 stuck |
| Inside the lumen | 100 % of 200 000 positions |
| Pressure per bubble | 4.73–11.45 kPa, inside the field's range 4.72–11.54 kPa (35–87 mmHg), all finite. svSolver pressure is relative to the LPN's reference, taken as gauge here (not checked); the record's aortic 40–76 mmHg is of the same order |
| Runtime, 1000 bubbles × 200 frames (2 s at 100 Hz) | **70 s**, peak RSS 1.71 GB (+0.37 GB over `load_flow`) |

## Full chain: hybrid `main_RF` + DAS

`tools/validation/pulsatile_rf.py`: STL from the CFD boundary (`Boundary.stl_facets`, inflow and
caps included), 2 × 4 × 1.6 mm box on the left coronary (`wall_lca1`), the example
notebooks' tiny settings (16 elements, PPW 3, 205 µm grid, pulse inversion, 100 Hz),
3 frames from 10 % of the cycle (early systole).

| | |
|---|---|
| trajectories, 30 000 bubbles × 3 frames × 2 pulses | 30 s |
| bubbles near the box (kept) / in the box per frame | 40 / 22, 21, 18 |
| `main_RF` (CPU, k-Wave OMP, 3 frames) | 10 s, RF 2 × 16 × 544 per frame, finite |
| DAS | 51 × 58 × 3, 6 ms |

![DAS frames](figures/flow-pulsatile-das.png)

Bubble paths over one cycle (300 bubbles, 100 Hz), coloured by cardiac phase, with the
aortic inflow waveform at the 20 stored steps:

![paths](figures/flow-pulsatile-paths.png)

## Findings and open questions (developer)

1. **B-332, period detection** on real data: was wrong without warning when the cycle starts
   in a flat phase. Fixed by the developer's choice (D-43): compare the closing change with
   the neighbouring step changes, with a quadratic extrapolation from both ends as a second
   opinion; it warns whenever the two disagree or the first is unclear.
2. **B-334, time resolution**: 20 steps per cycle make the interpolation choice matter
   (3 % median, 31 % p95 of the path). `generate_trajectories` now warns above a 25 %
   peak-speed change per stored step (here 56 %) and records it (D-43). The saved CFD
   step must resolve the waveform (≥ ~100 steps per cycle here); matching the PRF is not
   needed: the tracker integrates continuously between saved steps.
3. Memory is dominated by the mesh (1.2 kB per tet measured), not the series: by
   extrapolation a 5 M-tet patient mesh would need ≈ 6 GB before any step is read.
4. Not covered by this case: inflow reversal at the inlet (B-247 path), a deforming
   wall (the FSI result of the same model is available, 179 MB, but moving meshes are
   out of scope, D-33), several cycles with cycle-to-cycle variation.
