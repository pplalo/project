"""Quick-look plots for simulation results."""

from __future__ import annotations

import matplotlib.pyplot as plt

from .simulate import SimulationResult


def plot_states(result: SimulationResult, ax=None):
    """All states against time."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    for name, series in zip(result.model.state_names, result.y):
        ax.plot(result.t, series, label=name)
    ax.set_xlabel("t")
    ax.set_title(type(result.model).__name__)
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


def plot_phase(result: SimulationResult, x: str, y: str, ax=None):
    """Phase portrait of state ``y`` against state ``x``."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.plot(result[x], result[y], lw=0.8)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"Phase portrait: {y} vs {x}")
    ax.grid(alpha=0.3)
    return ax
