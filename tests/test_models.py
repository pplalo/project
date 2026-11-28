import numpy as np
import pytest

from dynsim import Lorenz, MassSpringDamper, Pendulum, simulate


def test_undamped_oscillator_matches_analytic_solution():
    model = MassSpringDamper(m=2.0, c=0.0, k=8.0)
    res = simulate(model, y0=[1.0, 0.0], t_span=(0, 10))
    omega = np.sqrt(model.k / model.m)
    assert res.success
    np.testing.assert_allclose(res["x"], np.cos(omega * res.t), atol=1e-6)


def test_pendulum_conserves_energy_without_damping():
    res = simulate(Pendulum(b=0.0), y0=[2.5, 0.0], t_span=(0, 20), method="DOP853")
    e = res.energy()
    assert np.ptp(e) / e[0] < 1e-6


def test_damping_dissipates_energy():
    res = simulate(Pendulum(b=0.3), y0=[1.0, 0.0], t_span=(0, 20))
    assert res.energy()[-1] < 0.05 * res.energy()[0]


def test_lorenz_stays_on_bounded_attractor():
    res = simulate(Lorenz(), y0=[1.0, 1.0, 1.0], t_span=(0, 40), n_points=4000)
    assert np.abs(res.y).max() < 100


def test_wrong_initial_state_size_raises():
    with pytest.raises(ValueError):
        simulate(Pendulum(), y0=[1.0], t_span=(0, 1))
