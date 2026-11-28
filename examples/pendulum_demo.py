"""Simulate a damped pendulum and save time-series and phase-portrait plots.

Run: python examples/pendulum_demo.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dynsim import Pendulum, simulate
from dynsim.plotting import plot_phase, plot_states

out = Path(__file__).resolve().parent.parent / "output"
out.mkdir(exist_ok=True)

model = Pendulum(L=1.0, b=0.2)
result = simulate(model, y0=[2.8, 0.0], t_span=(0, 30), n_points=3000)
print(f"Solver: {result.message}")
print(f"Energy: start {result.energy()[0]:.3f} J, end {result.energy()[-1]:.3f} J")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
plot_states(result, ax=ax1)
plot_phase(result, "theta", "omega", ax=ax2)
fig.tight_layout()
fig.savefig(out / "pendulum.png", dpi=120)
print(f"Saved {out / 'pendulum.png'}")
