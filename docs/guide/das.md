# Delay-and-sum

Two beamformers reconstruct B-mode images from the RF of a run. Both take `rf.h5`, a list of part files, a run
folder or a MATLAB results folder (`Frame_<n>.mat`), read the settings stored in the RF file (or a settings
object or `.mat` file), stream the frames from disk, and return `(img, x, y)`: the log-compressed image
`Nx × Ny × Nframes` [dB, axial × lateral] and the axial and lateral pixel coordinates [m].

| | `reconstruction.das_reconstruction` | `reconstruction.das_reconstruction_general` |
|---|---|---|
| Arrays and transmits | linear array; plane wave without steering, or diverging wave | linear and curved arrays, steering, focusing |
| Pixel size | λ/5 | λ/4 |
| PROTEUS function | `DAS_reconstruction.m` | `DAS_reconstruction_general.m` |

## Steps

1. Combine the pulses of the pulsing scheme ([Transmit](transmit.md#pulsing-schemes)).
2. Time axis: correct for the time to the pulse peak, the lens delay and k-Wave's staggered grid;
   time gain compensation for the tissue attenuation (`time_gain_compensation`).
3. Hilbert transform along time, then the sparse DAS matrix (element samples → pixels, built in blocks of
   pixels, `compute_das_matrix`, `compute_das_matrix_general`), magnitude and log compression.

The DAS matrix of an identical call is cached (`cache=True`, no result change; `clear_das_matrix_cache`).

## Options

- **Sample interpolation** (`interpolation`): `"nearest"` (PROTEUS) or `"linear"` (D-20); it follows the compat
  mode unless given.
- **Image axes and apodization** (`proteus_compat=False`, D-21): by default the axes span the simulation domain
  (lateral `Ymin..Ymax`; axial `max(Xmin, 0)..Xmax` in the reference beamformer, `Xmin..Xmax` in the general one),
  and in the general beamformer pixels whose transmit ray comes from a switched-off element
  (`Transmit.Apodization == 0`) are masked. `proteus_compat=True` restores PROTEUS's axes (lateral `±width/2`, reference axial `0..Xmax`) and
  ignores the apodization.
- **Receive aperture**: an element contributes to a pixel within an acceptance angle. How the angle is computed
  at and above the array face (`das_abs_depth_angle`, [Q-102](../QUIRKS.md#q-102)) and whether pixels on or
  behind the transducer face are masked (`das_face_mask`, [Q-243](../QUIRKS.md#q-243)) are compat options.
- **Time to peak**: `I/Fs` (PROTEUS, one transmit sample late) or `(I−1)/Fs` (`zero_based_time_to_peak`,
  [Q-100](../QUIRKS.md#q-100)).

The native and MATLAB DAS images are compared in the
[MATLAB-compat build](../matlab-compat/index.md#options-that-follow-the-switch). Notebook
[`04_das_and_pulsing`](https://github.com/POF-ultrasound/pyproteus/blob/main/examples/04_das_and_pulsing.ipynb)
shows both beamformers and both interpolations.
