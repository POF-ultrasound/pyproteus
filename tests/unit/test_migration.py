"""Synthetic point targets and RF file integration for plane-wave migration."""

import numpy as np
import pytest

from pyproteus.io.frames import RFWriter, iter_rf_source
from pyproteus.reconstruction import (
    das_reconstruction_general,
    fk_migration,
    lu_migration,
    reconstruct_general,
)
from tests.unit.test_reconstruction import general_settings


@pytest.mark.parametrize("migrate", [fk_migration, lu_migration])
@pytest.mark.parametrize("angle,t0", [(0, 0), (15, -0.75e-6), (-15, 1.2e-6)])
def test_migration_localizes_point_target(migrate, angle, t0) -> None:
    c, fs, pitch = 1500, 24e6, 0.15e-3
    n_elements, n_samples = 64, 460
    target_x, target_y = 8e-3, 1.5e-3
    element_y = (np.arange(n_elements) - (n_elements - 1) / 2) * pitch
    theta = np.deg2rad(angle)
    tx = target_x * np.cos(theta) + target_y * np.sin(theta) - (element_y * np.sin(theta)).min()
    echo = (tx + np.hypot(target_x, target_y - element_y)) / c
    t = t0 + np.arange(n_samples) / fs
    delay = t[None, :] - echo[:, None]
    rf = np.cos(2 * np.pi * 3e6 * delay) * np.exp(-((4e6 * delay) ** 2))

    image, x, y = migrate(rf, fs=fs, pitch=pitch, c=c, angle=angle, t0=t0, lateral_upsampling=4)
    assert image.shape == (x.size, y.size)
    assert np.isfinite(image).all()
    np.testing.assert_allclose(y[[0, -1]], element_y[[0, -1]])
    ix, iy = np.unravel_index(image.argmax(), image.shape)
    assert abs(x[ix] - target_x) <= 2 * c / (2 * fs)
    assert abs(y[iy] - target_y) <= 1.25 * pitch


@pytest.mark.parametrize("method", ["fk", "lu"])
def test_migration_reconstruction_uses_rf_settings(tmp_path, method) -> None:
    folder, settings = general_settings(tmp_path, config="Linear")
    file = tmp_path / "rf.h5"
    writer = RFWriter(file, settings=settings, sequence=("pulse",), num_frames=2)
    for frame in iter_rf_source(folder):
        writer.write_frame(frame.frame, frame.rf, frame.dt)

    actual = reconstruct_general(file, method=method)
    expected = reconstruct_general(folder, settings, method=method)
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, reference)
    image, x, y = actual
    _, das_x, das_y = das_reconstruction_general(folder, settings)
    np.testing.assert_array_equal(x, das_x)
    np.testing.assert_array_equal(y, das_y)
    assert image.shape == (x.size, y.size, 2)
    np.testing.assert_array_equal(image.max(axis=(0, 1)), [0, 0])


def test_general_defaults_to_das_and_migration_requires_linear_plane_wave(tmp_path) -> None:
    folder, settings = general_settings(tmp_path)
    for value, reference in zip(
        reconstruct_general(folder, settings),
        das_reconstruction_general(folder, settings),
        strict=True,
    ):
        np.testing.assert_array_equal(value, reference)
    with pytest.raises(ValueError, match="plane-wave transmit on a linear array"):
        reconstruct_general(folder, settings, method="fk")
    settings.Transducer.Configuration = "Linear"
    settings.Transmit.LateralFocus = 0.01
    with pytest.raises(ValueError, match="plane-wave transmit on a linear array"):
        reconstruct_general(folder, settings, method="lu")
