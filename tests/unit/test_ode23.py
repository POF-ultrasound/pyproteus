"""Unit tests for ``pyproteus.numerics.ode23`` against analytical solutions (no MATLAB)."""

from __future__ import annotations

import numpy as np
import pytest

from pyproteus.numerics import ode23, ode45, odeset
from pyproteus.numerics.ode23 import _A, _B, _C, _E, _hermite


def bound(y_exact, rtol, atol):
    """Accuracy class (D-13): 10*RelTol*max|y| + AbsTol per component."""
    return 10 * rtol * np.max(np.abs(y_exact), axis=0) + atol


def test_tableau_consistency() -> None:
    np.testing.assert_allclose(_A.sum(axis=1), _C, atol=1e-15)
    assert _B.sum() == pytest.approx(1.0, abs=1e-15)
    assert _E.sum() == pytest.approx(0.0, abs=1e-15)
    for k in range(3):  # 3rd order: sum b c^k = 1/(k+1), k = 0..2
        assert _B @ _C**k == pytest.approx(1 / (k + 1), abs=1e-15)
    assert pytest.approx(1 / 6, abs=1e-15) == _B @ (_A @ _C)
    b2 = _B - _E  # Bogacki & Shampine (1989) embedded weights
    np.testing.assert_allclose(b2, [7 / 24, 1 / 4, 1 / 3, 1 / 8], rtol=0, atol=1e-16)
    for k in range(2):
        assert b2 @ _C**k == pytest.approx(1 / (k + 1), abs=1e-15)
    assert b2 @ _C**2 != pytest.approx(1 / 3, abs=1e-6)


def test_steps_scale_with_tolerance() -> None:
    """3(2) pair: nsteps grows like RelTol^(-1/3)."""

    def n(rtol):
        osc = lambda t, y: np.array([y[1], -y[0]])  # noqa: E731
        return ode23(osc, [0, 20], [1.0, 0.0], odeset(RelTol=rtol, AbsTol=1e-14)).stats.nsteps

    ratio = n(1e-9) / n(1e-6)
    assert 10 ** (3 / 3) * 0.7 < ratio < 10 ** (3 / 3) * 1.4


@pytest.mark.parametrize("rtol", [1e-3, 1e-5, 1e-7])
def test_exponential_decay(rtol) -> None:
    atol = 1e-3 * rtol
    tspan = np.linspace(0, 3, 31)
    r = ode23(lambda t, y: -2.0 * y, tspan, [3.0], odeset(RelTol=rtol, AbsTol=atol))
    exact = 3 * np.exp(-2 * tspan)[:, None]
    assert np.all(np.abs(r.y - exact) <= bound(exact, rtol, atol))
    np.testing.assert_array_equal(r.t, tspan)


def test_harmonic_oscillator_and_backward() -> None:
    rtol, atol = 1e-6, 1e-9
    tspan = np.linspace(0, -4, 41)
    r = ode23(
        lambda t, y: np.array([y[1], -y[0]]), tspan, [1.0, 0.0], odeset(RelTol=rtol, AbsTol=atol)
    )
    exact = np.stack([np.cos(tspan), -np.sin(tspan)], axis=1)
    assert np.all(np.abs(r.y - exact) <= bound(exact, rtol, atol))
    r2 = ode23(lambda t, y: -y, [1.0, -1.0], [1.0], odeset(RelTol=rtol, AbsTol=atol))
    assert r2.t[-1] == -1.0 and np.all(np.diff(r2.t) < 0)
    assert abs(r2.y[-1, 0] - np.exp(2.0)) <= 10 * rtol * np.exp(2.0)


def test_close_to_ode45() -> None:
    f = lambda t, y: np.array([y[1], (1 - y[0] ** 2) * y[1] - y[0]])  # noqa: E731
    tspan = np.linspace(0, 10, 101)
    o = odeset(RelTol=1e-6, AbsTol=1e-8)
    a, b = ode23(f, tspan, [2.0, 0.0], o).y, ode45(f, tspan, [2.0, 0.0], o).y
    assert np.all(np.abs(a - b) <= bound(b, 1e-6, 1e-8))


def test_hermite_interpolant_third_order() -> None:
    """Dense output error on y' = cos t falls like h^4 per step (cubic Hermite)."""
    errs = []
    for h in (0.2, 0.1, 0.05):
        y0, y1 = np.sin(0.3), np.sin(0.3 + h)
        f0, f1 = np.cos(0.3), np.cos(0.3 + h)
        th = np.linspace(0, 1, 11)
        approx = _hermite(y0, y1, f0, f1, h, th)
        errs.append(np.max(np.abs(approx - np.sin(0.3 + th * h))))
    assert errs[0] / errs[1] == pytest.approx(16, rel=0.15)
    assert errs[1] / errs[2] == pytest.approx(16, rel=0.15)
    # interpolant hits both ends exactly
    assert _hermite(1.0, 2.0, 3.0, 4.0, 0.5, 0.0) == 1.0
    assert _hermite(1.0, 2.0, 3.0, 4.0, 0.5, 1.0) == 2.0


def test_refine_default_one_and_two_point_output() -> None:
    r = ode23(lambda t, y: -y, [0, 2], [1.0])
    np.testing.assert_array_equal(r.t, r.t_steps)
    r4 = ode23(lambda t, y: -y, [0, 2], [1.0], odeset(Refine=4))
    assert r4.t.size == 4 * (r4.t_steps.size - 1) + 1
    assert np.all(np.diff(r4.t) > 0)


def test_no_eps_sized_last_step() -> None:
    """Accumulated round-off (10 x 0.1 != 1) must not create a duplicate final time."""
    r = ode23(lambda t, y: np.array([-1.0]), [0, 1], [1.0], odeset(InitialStep=0.1))
    assert np.all(np.diff(r.t) > 0) and r.t[-1] == 1.0


def test_max_step_default_and_option() -> None:
    r = ode23(lambda t, y: np.zeros(1), [0, 1], [1.0])
    assert np.max(np.diff(r.t_steps)) <= 0.1 + 1e-15
    r = ode23(lambda t, y: np.zeros(1), [0, 1], [1.0], odeset(MaxStep=0.03))
    assert np.max(np.diff(r.t_steps)) <= 0.03 + 1e-15


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def test_terminal_event_smooth_and_tspan_output() -> None:
    w = 2.0
    tspan = np.linspace(0, 3, 31)
    ev = lambda t, y: (y[0] - 0.5, 1, -1)  # noqa: E731
    r = ode23(
        lambda t, y: np.array([-w * y[1], w * y[0]]),
        tspan,
        [1.0, 0.0],
        odeset(RelTol=1e-7, AbsTol=1e-10, Events=ev),
    )
    te = np.arccos(0.5) / w
    assert r.te.size == 1 and r.ie[0] == 0 and r.stopped
    assert abs(r.te[0] - te) < 1e-6
    np.testing.assert_array_equal(r.t[:-1], tspan[tspan < r.te[0]])
    assert r.t[-1] == r.te[0]
    np.testing.assert_array_equal(r.y[-1], r.ye[0])
    assert abs(r.ye[0, 0] - 0.5) < 1e-6


def test_nonterminal_events_all_reported() -> None:
    w = 2.0
    ev = lambda t, y: (y[1] - 0.25, 0, 1)  # noqa: E731  increasing only
    r = ode23(
        lambda t, y: np.array([-w * y[1], w * y[0]]),
        [0, 10],
        [1.0, 0.0],
        odeset(RelTol=1e-7, AbsTol=1e-10, Events=ev),
    )
    k = np.arange(4)
    expected = (np.arcsin(0.25) + 2 * np.pi * k) / w
    np.testing.assert_allclose(r.te, expected, atol=1e-6)
    assert not r.stopped and r.t[-1] == 10


@pytest.mark.parametrize(("direction", "fires"), [(0, True), (1, False), (-1, True)])
def test_direction_filter(direction, fires) -> None:
    ev = lambda t, y: (y[0] - 0.4, 1, direction)  # noqa: E731  y decreasing through 0.4
    r = ode23(lambda t, y: np.array([-1.0]), [0, 1], [1.0], odeset(Events=ev))
    assert (r.te.size == 1) == fires
    if fires:
        assert abs(r.te[0] - 0.6) < 1e-12


@pytest.mark.parametrize(("direction", "fires"), [(0, True), (1, True), (-1, False)])
def test_direction_backward(direction, fires) -> None:
    """Direction is the change along the integration (here backwards in t)."""
    ev = lambda t, y: (y[0] - 1.5, 1, direction)  # noqa: E731
    r = ode23(lambda t, y: np.array([-1.0]), [0, -2], [1.0], odeset(Events=ev))
    assert (r.te.size == 1) == fires
    if fires:
        assert abs(r.te[0] + 0.5) < 1e-12 and r.t[-1] == r.te[0]


def test_piecewise_constant_event_located_at_jump() -> None:
    """Exit-vessel-like event (index > 0 inside, 0 outside): bisection converges to the jump."""
    ev = lambda t, y: (float(y[0] > 0.37) * 7.0, 1, 0)  # noqa: E731
    r = ode23(lambda t, y: np.array([-1.0]), [0, 2], [1.0], odeset(Events=ev))
    assert abs(r.te[0] - 0.63) < 1e-14
    assert r.ye[0, 0] <= 0.37  # te is where the event has happened


def test_zero_to_nonzero_is_an_event() -> None:
    ev = lambda t, y: (float(y[0] > 2.21), 1, 0)  # noqa: E731
    r = ode23(lambda t, y: np.array([1.0]), [0, 2], [1.0], odeset(Events=ev))
    assert abs(r.te[0] - 1.21) < 1e-12


def test_zero_at_t0_is_nonterminal() -> None:
    ev = lambda t, y: (y[0] - 1.0, 1, 0)  # noqa: E731
    r = ode23(lambda t, y: np.array([-1.0]), [0, 1], [1.0], odeset(Events=ev))
    assert r.te.size == 1 and r.te[0] < 1e-14
    assert not r.stopped and r.t[-1] == 1.0


def test_terminal_and_nonterminal_in_one_step_ordered() -> None:
    ev = lambda t, y: (y[[0, 0]] - [0.8, 0.5], [0, 1], [0, 0])  # noqa: E731
    r = ode23(lambda t, y: np.array([-1.0]), [0, 1], [1.0], odeset(Events=ev, InitialStep=0.9))
    np.testing.assert_allclose(r.te, [0.2, 0.5], atol=1e-12)
    np.testing.assert_array_equal(r.ie, [0, 1])
    assert r.stopped and r.t[-1] == r.te[-1]


def test_simultaneous_components_all_reported() -> None:
    """PROTEUS' exitVesselFcn returns the same value three times."""
    ev = lambda t, y: (np.full(3, float(y[0] > 0.5)), np.ones(3), np.zeros(3))  # noqa: E731
    r = ode23(lambda t, y: np.array([-1.0]), [0, 1], [1.0], odeset(Events=ev))
    np.testing.assert_array_equal(r.ie, [0, 1, 2])
    assert np.all(r.te == r.te[0])


def test_no_events_fields_empty() -> None:
    r = ode23(lambda t, y: -y, [0, 1], [1.0, 2.0])
    assert r.te.size == 0 and r.ie.size == 0 and r.ye.shape == (0, 2)


def test_ode45_rejects_events() -> None:
    with pytest.raises(NotImplementedError):
        ode45(lambda t, y: -y, [0, 1], [1.0], odeset(Events=lambda t, y: (y, 1, 0)))


@pytest.mark.parametrize(
    ("kwargs", "msg"),
    [
        (dict(tspan=[0]), "at least 2"),
        (dict(tspan=[0, 0]), "differ"),
        (dict(tspan=[0, 2, 1]), "monotone|strictly"),
        (dict(options={"RelTol": 0}), "positive"),
        (dict(options={"MaxStep": -1}), "MaxStep"),
        (dict(options={"Foo": 1}), "unsupported"),
        (dict(options={"AbsTol": [1, 2, 3]}), "AbsTol"),
    ],
)
def test_argument_errors(kwargs, msg) -> None:
    args = dict(tspan=[0, 1], options=None) | kwargs
    with pytest.raises(ValueError, match=msg):
        ode23(lambda t, y: -y, args["tspan"], [1.0, 2.0], args["options"])


def test_zero_at_step_end_then_return_is_new_event() -> None:
    """+ -> 0 (exit, nonterminal) then 0 -> + (re-entry): two events; staying at 0: none."""

    def ev(t, y):
        inside = float(abs(y[0] - 0.5) > 0.2)  # 0 while 0.3 <= y <= 0.7
        return np.array([inside]), [0], [0]

    r = ode23(lambda t, y: np.array([-1.0]), [0, 1], [1.0], odeset(Events=ev, MaxStep=0.05))
    np.testing.assert_allclose(r.te, [0.3, 0.7], atol=1e-12)
