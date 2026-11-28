# dynsim

Modeling and simulation of physical / dynamical systems in Python, built on
NumPy, SciPy (`solve_ivp`) and matplotlib.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Usage

```python
from dynsim import Pendulum, simulate
from dynsim.plotting import plot_phase

result = simulate(Pendulum(b=0.2), y0=[2.8, 0.0], t_span=(0, 30))
plot_phase(result, "theta", "omega")
```

Run the example: `python examples/pendulum_demo.py` (writes `output/pendulum.png`).
Run the tests: `pytest`.

## Adding a model

Subclass `Model` in `src/dynsim/models.py`: declare parameters as dataclass
fields, set `state_names` in `__post_init__`, and implement `rhs(t, y)`
returning dy/dt. Optionally implement `energy(t, y)` to monitor a conserved
quantity. For stiff systems pass `method="Radau"` or `"BDF"` to `simulate`.

## Layout

| Path | Contents |
|---|---|
| `src/dynsim/model.py` | `Model` base class |
| `src/dynsim/models.py` | Mass–spring–damper, pendulum, Lorenz |
| `src/dynsim/simulate.py` | `simulate()` and `SimulationResult` |
| `src/dynsim/plotting.py` | Time-series and phase-portrait plots |
| `tests/` | Analytic-solution and conservation checks |
| `examples/` | Runnable demos |
