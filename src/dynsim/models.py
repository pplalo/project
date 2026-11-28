"""Example physical models. Copy one as a template for your own system."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Model


@dataclass
class MassSpringDamper(Model):
    """m x'' + c x' + k x = F(t). States: x, v."""

    m: float = 1.0
    c: float = 0.0
    k: float = 1.0

    def __post_init__(self):
        self.state_names = ("x", "v")

    def force(self, t: float) -> float:
        return 0.0

    def rhs(self, t, y):
        x, v = y
        return np.array([v, (self.force(t) - self.c * v - self.k * x) / self.m])

    def energy(self, t, y):
        x, v = y
        return 0.5 * self.m * v**2 + 0.5 * self.k * x**2


@dataclass
class Pendulum(Model):
    """Nonlinear damped pendulum: theta'' = -(g/L) sin(theta) - b theta'. States: theta, omega."""

    g: float = 9.81
    L: float = 1.0
    b: float = 0.0
    m: float = 1.0

    def __post_init__(self):
        self.state_names = ("theta", "omega")

    def rhs(self, t, y):
        theta, omega = y
        return np.array([omega, -(self.g / self.L) * np.sin(theta) - self.b * omega])

    def energy(self, t, y):
        theta, omega = y
        return 0.5 * self.m * (self.L * omega) ** 2 + self.m * self.g * self.L * (1 - np.cos(theta))


@dataclass
class Lorenz(Model):
    """Lorenz system (chaotic convection model). States: x, y, z."""

    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0

    def __post_init__(self):
        self.state_names = ("x", "y", "z")

    def rhs(self, t, s):
        x, y, z = s
        return np.array([
            self.sigma * (y - x),
            x * (self.rho - z) - y,
            x * y - self.beta * z,
        ])
