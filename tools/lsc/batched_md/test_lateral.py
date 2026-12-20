"""Unit tests for the two-axis BZP extension. No GPU or large models required."""

from types import SimpleNamespace
import json

import numpy as np
from ase import Atoms
import pytest
from ipi.inputs.motion.dynamics import InputDynamics
from ipi.engine.thermostats import ThermoLangevin
from ipi.utils.units import Constants
from driver import SlabWalls
from lateral import InputLateral, LateralBZP, lateral_input, validate_cell


def test_xml_and_piston_roundtrip():
    old = InputDynamics.fields
    with lateral_input():
        parser = InputDynamics.fields["barostat"][0]()
        assert isinstance(parser, InputLateral)
        baro = LateralBZP(gap=8.0, tau=50.0, thermostat=ThermoLangevin(tau=25.0))
        baro.p = 4.2
        parser.store(baro)
        reloaded = parser.fetch()
        assert (reloaded.gap, reloaded.tau, reloaded.p[0]) == (8.0, 50.0, 4.2)
    assert InputDynamics.fields is old


def test_validate():
    validate_cell(np.diag([8.0, 9.0, 15.0]), 5.0)
    for h in (
        np.diag([8.0, 9.0, 4.0]),
        np.diag([8.0, 0.0, 12.0]),
        [[8.0, 0.0, 1.0], [0.0, 9.0, 0.0], [0.0, 0.0, 12.0]],
    ):
        with pytest.raises(ValueError):
            validate_cell(np.asarray(h), 5.0)


@pytest.mark.parametrize("rate", [0.0, -0.017, 0.023])
def test_reversible_centroid_step(rate):
    # This includes a skew xy cell, two internal modes, and nonzero z momentum.
    rng = np.random.default_rng(42)
    nm = SimpleNamespace(qnm=rng.normal(size=(3, 6)), pnm=rng.normal(size=(3, 6)))
    h = np.array([[10.0, 1.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 15.0]])
    cell = SimpleNamespace(h=h.copy())
    q, p = nm.qnm.copy(), nm.pnm.copy()
    baro = SimpleNamespace(
        qdt=0.4,
        p=[rate],
        m=[1.0],
        cell=cell,
        nm=nm,
        beads=SimpleNamespace(m=np.array([1.0, 2.0])),
    )
    LateralBZP.qcstep(baro)
    np.testing.assert_allclose(cell.h[:2], h[:2] * np.exp(rate * 0.4))
    np.testing.assert_array_equal(cell.h[2], h[2])
    np.testing.assert_array_equal(nm.qnm[1:], q[1:])
    np.testing.assert_array_equal(nm.pnm[1:], p[1:])
    np.testing.assert_allclose(
        nm.qnm[0, 2::3], q[0, 2::3] + 0.4 * p[0, 2::3] / [1.0, 2.0]
    )
    np.testing.assert_array_equal(nm.pnm[0, 2::3], p[0, 2::3])
    baro.qdt *= -1
    LateralBZP.qcstep(baro)
    np.testing.assert_allclose(cell.h, h, rtol=1.0e-13)
    np.testing.assert_allclose(nm.pnm, p, rtol=1.0e-13)
    np.testing.assert_allclose(nm.qnm, q, rtol=1.0e-13)


@pytest.mark.parametrize("b", [1, 32])
@pytest.mark.parametrize("height", [15.0, 35.0])
def test_pressure_kick(b, height):
    # Integrate centroid kinetic energy under a constant kick independently
    # by Simpson quadrature, including the log-area measure and external work.
    pc = np.array([1.0, -2.0, 130.0])
    f = np.array([0.5, 2.0, -1234.0])
    dt = 0.2
    volume = 90 * height
    gap = 5.0
    mass = 1.5
    T = b * 0.001

    def kick(target):
        piston = SimpleNamespace(
            cell=SimpleNamespace(V=volume, h=np.diag([9.0, 10.0, height])),
            beads=SimpleNamespace(nbeads=b, pc=pc, m=np.array([mass])),
            forces=SimpleNamespace(mts_forces=[SimpleNamespace(f=np.tile(f, (b, 1)))]),
            pdt=[dt],
            p=np.zeros(1),
            temp=T,
            pext=target,
            gap=gap,
            stress_mts=lambda level: np.diag(
                [1.0 / mass + 2.0, 4.0 / mass + 3.0, 1.0e10]
            )
            * b
            / volume,
        )
        piston.get_pot = lambda: LateralBZP.get_pot(piston)
        LateralBZP.pstep(piston)
        return piston.p[0]

    kinetic = (
        sum(
            w * np.sum((pc[:2] + f[:2] * dt * t) ** 2) / mass
            for t, w in [(0, 1), (0.5, 4), (1, 1)]
        )
        / 6
    )
    equilibrium = ((5 + kinetic) / 2 + Constants.kb * T / b) / (90 * gap)
    assert kick(equilibrium) == pytest.approx(0.0, abs=1.0e-12)
    assert kick(equilibrium - 0.01) == pytest.approx(2 * dt * b * 90 * gap * 0.01)
    assert kick(equilibrium + 0.01) == pytest.approx(-2 * dt * b * 90 * gap * 0.01)


def test_cubic_wall_force_and_shift(tmp_path):
    z = np.array([0.0, 0.6, 1.8, 2.1, 3.8, 4.0])
    np.savetxt(tmp_path / "table", np.column_stack([z, z**2, -2 * z]))
    spec = tmp_path / "walls.json"
    spec.write_text(json.dumps(dict(zlo=5, zhi=9, tables={"H": "table"})))
    w = SlabWalls(spec, Atoms("H"), interpolation="spline")
    x = np.array([[[1.0, 2.0, 6.5]], [[1.0, 2.0, 7.5]]])
    e, f = np.zeros(2), np.zeros_like(x)
    w.apply(x, e, f)
    np.testing.assert_allclose(e, 1.5**2 + 2.5**2 - 32)
    np.testing.assert_allclose(f[:, :, 2], [[2.0], [-2.0]])
    np.testing.assert_array_equal(f[:, :, :2], 0.0)
