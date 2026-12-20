"""Coupled xy pressure bath for i-PI 3.3.1, with a fixed physical gap.

The one piston is conjugate to log of the lateral *length*. Extend i-PI's
isotropic BZP splitting to two scaled axes. The unchanged fictitious mass
and Langevin thermostat set the piston timescale. Adapted from i-PI
engine/barostats.py (i-PI developers, GPL-3.0 or MIT).
"""

from contextlib import contextmanager
import math

import numpy as np
from ipi.engine.barostats import BaroBZP
from ipi.inputs.barostats import InputBaro
from ipi.inputs.motion.dynamics import InputDynamics
from ipi.utils.depend import dstrip
from ipi.utils.inputvalue import Input, InputValue
from ipi.utils.units import Constants, unit_to_user


def validate_cell(h, gap):
    if (
        not np.isfinite(h).all()
        or np.any(np.diag(h) <= 0)
        or np.any(h[2, :2] != 0)
        or np.any(h[:2, 2] != 0)
        or not 0 < gap <= h[2, 2]
    ):
        raise ValueError(
            "Require positive xy slab dimensions, perpendicular z and a wall gap within the box"
        )


class LateralBZP(BaroBZP):
    """Fixed cell shape, pressure in the volume A*gap, no piston work in z."""

    def __init__(self, *, gap, **kwargs):
        super().__init__(**kwargs)
        self.gap = gap

    def bind(self, beads, nm, cell, forces, **kwargs):
        validate_cell(cell.h, self.gap)
        if kwargs.get("nmts", 1) != 1:
            raise ValueError("Lateral PIMD expects a single force level")
        super().bind(beads, nm, cell, forces, **kwargs)

    def get_pot(self):
        # The inherited -kBT_P log(V) Jacobian is correct up to a constant
        # because V = A * Lz with constant Lz. The external work uses A*w.
        return (
            self.pext * self.beads.nbeads * self.cell.V * (self.gap / self.cell.h[2, 2])
        )

    def pstep(self, level=0):
        dt = self.pdt[level]
        b = self.beads.nbeads
        # i-PI sums over beads and divides by the full cell volume. The
        # in-plane virial plus the centroid kinetic estimator is extensive.
        stress = self.stress_mts(level)
        internal = self.cell.V * (stress[0, 0] + stress[1, 1])
        # Integrate the change of centroid kinetic stress during the kick.
        pc = dstrip(self.beads.pc).reshape(-1, 3)[:, :2]
        fc = dstrip(self.forces.mts_forces[level].f).mean(axis=0).reshape(-1, 3)[:, :2]
        masses = dstrip(self.beads.m)[:, None]
        correction = b * dt**2 * np.sum((pc + fc * (dt / 3)) * fc / masses)
        self.p += (
            dt * (internal - 2 * self.get_pot() + 2 * Constants.kb * self.temp)
            + correction
        )

    def qcstep(self):
        # Exact constant-piston drift. The open axis gets only free motion.
        dt = self.qdt
        t = dt * self.p[0] / self.m[0]
        scale = math.exp(t)
        drift = dt * (math.sinh(t) / t if t else 1.0)
        q = dstrip(self.nm.qnm)[0].reshape(-1, 3).copy()
        p = dstrip(self.nm.pnm)[0].reshape(-1, 3).copy()
        vel = p / dstrip(self.beads.m)[:, None]
        q[:, :2] = q[:, :2] * scale + drift * vel[:, :2]
        q[:, 2] += dt * vel[:, 2]
        p[:, :2] /= scale
        self.nm.qnm[0, :] = q.ravel()
        self.nm.pnm[0, :] = p.ravel()
        self.cell.h[:2, :2] *= scale

    def sample(self):
        """Return lateral area, height and physical centroid-virial pressure."""
        h = self.cell.h
        area = self.cell.V / h[2, 2]
        s = self.stress_mts(0)
        pressure = 0.5 * (s[0, 0] + s[1, 1]) / self.beads.nbeads * h[2, 2] / self.gap
        ang = unit_to_user("length", "angstrom", 1.0)
        return area * ang**2, h[2, 2] * ang, unit_to_user("pressure", "bar", pressure)


class InputLateral(InputBaro):
    """Explicit XML mode so stock i-PI cannot silently isotropically rescale a restart."""

    kind, opts = InputBaro.attribs["mode"]
    attribs = {
        **InputBaro.attribs,
        "mode": (kind, {**opts, "options": [*opts["options"], "lateral"]}),
    }
    fields = {
        **InputBaro.fields,
        "gap": (
            InputValue,
            dict(
                dtype=float,
                dimension="length",
                default=0.0,
                help="Physical separation of the two fixed z planes.",
            ),
        ),
    }

    def fetch(self):
        if self.mode.fetch() != "lateral":
            return super().fetch()
        Input.fetch(self)
        if self.vol_constraint.fetch() or len(self.hfix.fetch()):
            raise ValueError("Lateral mode already constrains cell shape and height")
        p = self.p.fetch().ravel()
        if (
            p.size > 1
            or not np.isfinite(p).all()
            or not self.tau.fetch() > 0
            or not self.gap.fetch() > 0
        ):
            raise ValueError(
                "Lateral mode requires one piston, a positive gap and a positive time constant"
            )
        baro = LateralBZP(
            thermostat=self.thermostat.fetch(),
            tau=self.tau.fetch(),
            gap=self.gap.fetch(),
        )
        if len(p):
            baro.p = p
        return baro

    def store(self, baro):
        if not isinstance(baro, LateralBZP):
            return super().store(baro)
        Input.store(self, baro)
        self.thermostat.store(baro.thermostat)
        self.mode.store("lateral")
        self.tau.store(baro.tau)
        self.p.store(baro.p)
        self.gap.store(baro.gap)


@contextmanager
def lateral_input():
    """Scope the extended parser to this runner's XML and checkpoint I/O."""
    fields = InputDynamics.fields
    InputDynamics.fields = {**fields, "barostat": (InputLateral, fields["barostat"][1])}
    try:
        yield
    finally:
        InputDynamics.fields = fields
