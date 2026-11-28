"""Base class for continuous-time dynamical models: dy/dt = f(t, y; params)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields

import numpy as np


@dataclass
class Model(ABC):
    """A system of first-order ODEs.

    Subclasses declare their parameters as dataclass fields, set ``state_names``
    and implement :meth:`rhs`. Higher-order equations are rewritten as
    first-order systems (e.g. position and velocity as two states).
    """

    state_names: tuple[str, ...] = field(default=(), init=False, repr=False)

    @abstractmethod
    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        """Return dy/dt at time ``t`` and state ``y``."""

    @property
    def n_states(self) -> int:
        return len(self.state_names)

    @property
    def params(self) -> dict[str, float]:
        return {f.name: getattr(self, f.name) for f in fields(self) if f.init}

    def energy(self, t: float, y: np.ndarray) -> float | None:
        """Optional conserved/monitored quantity. Override where meaningful."""
        return None
