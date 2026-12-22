# Transmit

## Pulse (`transmit.get_voltage_signal`, `get_pressure_signal`)

The driving voltage `Transmit.VoltageSignal` is built from `Transmit.Type`:

- `"Three-level"` (default): a three-level (−1, 0, +1) pulse of `NumberOfCycles` at `CenterFrequency`;
- `"Cosine envelope"`: a sine-phase burst with a `"Rectangular"` or `"Hann"` `Envelope`;
- `"Custom (pressure)"`: the given `PressureSignal` is used as it is.

The acoustic pressure pulse is the voltage convolved with the transmit impulse response
([Transducer](transducer.md#impulse-responses)). `AmplitudeMode = "Pressure"` scales it to the peak negative
pressure `AcousticPressure`; `"Voltage"` scales the voltage to `VoltageAmplitude` and reports the resulting
pressure. The mechanical index `MechanicalIndex` is the peak negative pressure [MPa] over √(centre frequency
[MHz]) (`transmit.compute_mechanical_index`). Signals are sampled at `Transmit.SamplingRate` (250 MHz by
default); the voltage and the impulse response are assumed to share one rate ([Q-81](../QUIRKS.md#q-81), a 1.1
item). A pulse without amplitude raises in the native build (option `validate_pulse_amplitude`,
[Q-82](../QUIRKS.md#q-82)); MATLAB gives NaN/Inf.

Before a k-Wave run, `acoustic.preprocess_transmit` low-pass filters both signals to what the grid supports and
resamples them to the k-Wave time step.

## Pulsing schemes

`Acquisition.PulsingScheme` sets the pulses of each frame (`acoustic.pulse_sequence`); every pulse type gets
its own k-Wave transmit run and RF:

| Scheme | Pulses | Combined in DAS as |
|---|---|---|
| `Standard` | full aperture | the pulse |
| `Pulse inversion` | `+p`, `−p` | sum (cancels the linear echo) |
| `Amplitude modulation` | odd elements, even elements, all elements | all − odd − even |
| `Amplitude modulation with pulse inversion` | odd, even, all with `−p` | all + odd + even |

`Acquisition.NumberOfPulses`, `TimeBetweenPulses` and `FrameRate` set the acquisition times at which the
bubbles are sampled ([Geometry and streamlines](geometry-flow.md#output)). `main_pressure_field` always
transmits with every element (`"full"`).
