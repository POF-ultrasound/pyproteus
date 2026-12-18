# Transducer

## Catalogue and model files

`Transducer.Type` selects a catalogue probe (`transducer.get_transducer_properties`): `P4-1`, `C1-6D`
(curved), `L22-14v`, `9L-D`, `RC6gV`, or `Custom linear` / other `Custom ...` types with the fields given by
hand. The catalogue sets the element count, pitch, element width and height, centre frequency, bandwidth,
elevation focus and, for curved arrays, the radius. A calibrated model file (PROTEUS `Transducer` format or a
Verasonics `Trans` struct; `C1-6D` ships with one) supplies measured impulse responses
(`transducer.load_transducer_model`).

`Transducer.Configuration` is `"Linear"` or `"Curved"`; every other value, including the catalogue's `"RCA"`
for `RC6gV`, gets the linear element geometry ([Q-80](../QUIRKS.md#q-80), a 1.1 item).

## Element geometry

`transducer.get_element_geometry` is the single definition of the array geometry, shared by the transmit delays,
the simulation domain, the integration points, the medium and DAS. A linear array lies in the plane `x = 0`,
centred about `y = 0`; a curved array subdivides an arc of radius `Radius` without kerf.

## Impulse responses

The transmit and receive impulse responses are either calibrated (model file) or estimated
(`ImpulseResponseType = "Estimate"`): a third-order Butterworth band-pass between `BandwidthLow` and
`BandwidthHigh` (−3 dB points), sampled at `SamplingRate` (`transducer.estimate_impulse_response`). pyproteus
designs and applies the filter in second-order sections, which is accurate where PROTEUS's transfer-function
form is ill-conditioned (D-17, [Q-83](../QUIRKS.md#q-83)).

## Integration points, lens and apodization

Each element is represented by integration points spread over its surface
(`acoustic.get_transducer_integration_points`), with lens delays for the elevation focus
(`get_transducer_integration_delays`). The points are off the grid: k-Wave sources and sensors are weighted
with the band-limited delta function of the grid (`acoustic.evaluate_delta_function`), so the element shape does
not depend on the grid spacing. The transducer drives k-Wave as a velocity (dipole) source by default; whether
the source is shifted to k-Wave's staggered velocity grid when `Transducer.SourceType` is absent is a compat
option (`staggered_source`, [Q-150](../QUIRKS.md#q-150); shifted in the native build).

On receive, the element signal is the weighted sum over its integration points, with lens delays and receive
apodization, convolved with the receive impulse response ([k-Wave and RF](kwave-rf.md#element-rf)).

## Transmit delays and apodization

`transducer.compute_delays` gives the element delays from `Transmit.LateralFocus` (a focus if > 0, a
virtual source if < 0; ±Inf is a plane wave for a linear array and a diverging wave from the centre of curvature
for a curved one) and the steering angle `Transmit.Angle` [deg], with `Transmit.DelayType = "Compute delays"`
(`"No delays"`: all elements at once). Apodization: `Transmit.ApodizationType` (uniform by default). See
[Transmit](transmit.md).
