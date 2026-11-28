"""Run a model through SciPy's ODE solvers and collect the result."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .model import Model


@dataclass
class SimulationResult:
    model: Model
    t: np.ndarray          # shape (n_times,)
    y: np.ndarray          # shape (n_states, n_times)
    success: bool
    message: str

    def __getitem__(self, name: str) -> np.ndarray:
        """Time series of one state by name, e.g. ``result["theta"]``."""
        return self.y[self.model.state_names.index(name)]

    def energy(self) -> np.ndarray:
        return np.array([self.model.energy(ti, yi) for ti, yi in zip(self.t, self.y.T)])


def simulate(
    model: Model,
    y0,
    t_span: tuple[float, float],
    n_points: int = 1000,
    method: str = "RK45",
    rtol: float = 1e-8,
    atol: float = 1e-10,
    **solver_kwargs,
) -> SimulationResult:
    """Integrate ``model`` from ``y0`` over ``t_span``.

    ``method`` is any ``scipy.integrate.solve_ivp`` method: use "RK45"/"DOP853"
    for non-stiff problems and "Radau"/"BDF"/"LSODA" for stiff ones.
    """
    y0 = np.asarray(y0, dtype=float)
    if model.n_states and y0.shape != (model.n_states,):
        raise ValueError(f"y0 must have {model.n_states} entries {model.state_names}, got {y0.shape}")

    t_eval = np.linspace(t_span[0], t_span[1], n_points)
    sol = solve_ivp(model.rhs, t_span, y0, method=method, t_eval=t_eval,
                    rtol=rtol, atol=atol, **solver_kwargs)
    return SimulationResult(model=model, t=sol.t, y=sol.y, success=sol.success, message=sol.message)
