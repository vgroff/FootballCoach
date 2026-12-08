"""Spin cost and the neural spin construction (engine/kicking.py,
agent_plans/pre_2v2_plan.md section 3): spin_cost_factors, spin_basis,
square_to_disc, spin_from_coefficients, and the cost actually reaching a kick.
"""
from __future__ import annotations

import dataclasses
import math
import random

import pytest

from footballcoach.config import load_physics_config
from footballcoach.engine.kicking import (
    KickingParams,
    kick_ball,
    kick_ball_from_direction,
    max_spin_rad_s,
    spin_basis,
    spin_cost_factors,
    spin_from_coefficients,
    square_to_disc,
)
from footballcoach.entities.ball import Ball
from footballcoach.mathutils import Vector3

_PREC = 0.6


@pytest.fixture(scope="module")
def params() -> KickingParams:
    return KickingParams.from_config()


def _spin_of_fraction(params: KickingParams, frac: float) -> Vector3:
    return Vector3(0.0, 0.0, frac * max_spin_rad_s(params, _PREC))


class TestConfig:
    def test_physics_json_values(self, params):
        d = load_physics_config()["kicking"]
        assert d["spin_error_mult"] == 0.5
        assert d["spin_speed_penalty"] == 0.2
        assert d["spin_cost_exponent"] == 1.5
        assert (params.spin_error_mult, params.spin_speed_penalty, params.spin_cost_exponent) == (0.5, 0.2, 1.5)

    def test_dataclass_defaults_match_physics_json(self, params):
        """Every KickingParams field with a default equals the live physics.json
        value (the old 8.0 / 0.2 max-spin defaults disagreed with 20 / 35)."""
        for f in dataclasses.fields(KickingParams):
            if f.default is not dataclasses.MISSING:
                assert getattr(params, f.name) == f.default, f.name


class TestSpinCostFactors:
    def test_zero_spin_is_free(self, params):
        assert spin_cost_factors(params, Vector3.zero(), _PREC) == (1.0, 1.0)

    def test_max_spin(self, params):
        sig, spd = spin_cost_factors(params, _spin_of_fraction(params, 1.0), _PREC)
        assert sig == pytest.approx(1.5)
        assert spd == pytest.approx(0.8)

    def test_half_spin_is_nonlinear(self, params):
        c = 0.5 ** 1.5
        sig, spd = spin_cost_factors(params, _spin_of_fraction(params, 0.5), _PREC)
        assert sig == pytest.approx(1.0 + 0.5 * c)
        assert spd == pytest.approx(1.0 - 0.2 * c)
        assert sig == pytest.approx(1.1768, abs=1e-4)
        assert spd == pytest.approx(0.9293, abs=1e-4)

    def test_depends_on_magnitude_not_axis(self, params):
        m = 0.7 * max_spin_rad_s(params, _PREC)
        a = spin_cost_factors(params, Vector3(m, 0.0, 0.0), _PREC)
        b = spin_cost_factors(params, Vector3(0.0, m / math.sqrt(2), m / math.sqrt(2)), _PREC)
        assert a == pytest.approx(b)

    def test_relative_to_own_max(self, params):
        """The same absolute spin costs a less precise kicker more."""
        spin = Vector3(0.0, 0.0, 25.0)
        lo = spin_cost_factors(params, spin, 0.2)
        hi = spin_cost_factors(params, spin, 0.9)
        assert lo[0] > hi[0] and lo[1] < hi[1]

    def test_zero_coefficients_restore_free_spin(self, params):
        free = dataclasses.replace(params, spin_error_mult=0.0, spin_speed_penalty=0.0)
        assert spin_cost_factors(free, _spin_of_fraction(free, 1.0), _PREC) == (1.0, 1.0)

    def test_speed_never_negative(self, params):
        _, spd = spin_cost_factors(params, _spin_of_fraction(params, 50.0), _PREC)
        assert spd == 0.0


class TestCostReachesTheKick:
    """release=False returns the KickPlan (speed, sigma) the release would use."""

    def _plans(self, params, fn, **kw):
        ball = Ball.at_rest(Vector3(0.0, 0.0, 0.0))
        spin_full = _spin_of_fraction(params, 1.0)
        common = dict(power_fraction=0.7, kick_precision=_PREC, kick_power_attr=0.6, rng_reduction=0.0,
                      rng=random.Random(0), params=params, release=False, **kw)
        free = fn(ball, Vector3(0.0, 0.0, 0.0), spin=Vector3.zero(), **common)
        spun = fn(ball, Vector3(0.0, 0.0, 0.0), spin=spin_full, **common)
        return free, spun

    def test_kick_ball_from_direction(self, params):
        free, spun = self._plans(params, kick_ball_from_direction, direction_unit3=Vector3(1.0, 0.0, 0.0))
        assert spun.sigma == pytest.approx(free.sigma * 1.5)
        assert spun.speed == pytest.approx(free.speed * 0.8)

    def test_kick_ball(self, params):
        free, spun = self._plans(params, kick_ball, aim_point=Vector3(20.0, 0.0, 0.11))
        assert spun.sigma == pytest.approx(free.sigma * 1.5)
        assert spun.speed == pytest.approx(free.speed * 0.8)


class TestSquareToDisc:
    def test_axes_map_to_themselves(self):
        for u in (-1.0, -0.4, 0.0, 0.3, 1.0):
            assert square_to_disc(u, 0.0) == pytest.approx((u, 0.0))
            assert square_to_disc(0.0, u) == pytest.approx((0.0, u))

    def test_corners_on_unit_circle(self):
        for u in (-1.0, 1.0):
            for v in (-1.0, 1.0):
                x, y = square_to_disc(u, v)
                assert math.hypot(x, y) == pytest.approx(1.0)
                assert abs(x) == pytest.approx(abs(y))

    def test_square_lands_inside_disc_and_edges_on_circle(self):
        n = 21
        for i in range(n):
            for j in range(n):
                u, v = -1.0 + 2.0 * i / (n - 1), -1.0 + 2.0 * j / (n - 1)
                r = math.hypot(*square_to_disc(u, v))
                assert r <= 1.0 + 1e-12
                if abs(u) == 1.0 or abs(v) == 1.0:
                    assert r == pytest.approx(1.0)

    def test_odd_in_each_coordinate(self):
        x, y = square_to_disc(0.3, -0.7)
        assert square_to_disc(-0.3, -0.7) == pytest.approx((-x, y))
        assert square_to_disc(0.3, 0.7) == pytest.approx((x, -y))


def _magnus_dir(spin: Vector3, v: Vector3) -> Vector3:
    """Direction of the Magnus force, spin x v (ball_physics.py)."""
    return spin.cross(v)


class TestSpinBasis:
    @pytest.mark.parametrize("d", [
        Vector3(1.0, 0.0, 0.0), Vector3(0.3, -0.8, 0.0), Vector3(0.6, 0.5, 0.4), Vector3(-0.2, 0.1, 0.7),
    ])
    def test_orthonormal_and_perpendicular_to_kick(self, d):
        d = d.normalized()
        top, side = spin_basis(d)
        assert top.length() == pytest.approx(1.0)
        assert side.length() == pytest.approx(1.0)
        assert top.dot(side) == pytest.approx(0.0, abs=1e-12)
        assert top.dot(d) == pytest.approx(0.0, abs=1e-12)
        assert side.dot(d) == pytest.approx(0.0, abs=1e-12)
        assert top.z == pytest.approx(0.0, abs=1e-12)   # topspin axis is horizontal

    def test_flat_kick_side_axis_is_up(self):
        _, side = spin_basis(Vector3(0.0, 1.0, 0.0))
        assert (side.x, side.y, side.z) == pytest.approx((0.0, 0.0, 1.0))

    def test_positive_topspin_dips_positive_sidespin_curls_left(self, params):
        d = Vector3(1.0, 0.0, 0.0)
        v = d * 20.0
        top = spin_from_coefficients(params, d, 1.0, 0.0, _PREC)
        side = spin_from_coefficients(params, d, 0.0, 1.0, _PREC)
        assert _magnus_dir(top, v).z < 0.0                 # pushes the ball down
        assert _magnus_dir(side, v).y > 0.0                # to the kicker's left (+y facing +x)

    def test_vertical_kick_falls_back(self):
        top, side = spin_basis(Vector3(0.0, 0.0, 1.0))
        assert (top.x, top.y, top.z) == pytest.approx((1.0, 0.0, 0.0))
        assert side.length() == pytest.approx(1.0)


class TestSpinFromCoefficients:
    def test_zero_is_zero(self, params):
        s = spin_from_coefficients(params, Vector3(1.0, 0.0, 0.0), 0.0, 0.0, _PREC)
        assert (s.x, s.y, s.z) == (0.0, 0.0, 0.0)

    def test_magnitude_is_disc_radius_times_max_spin(self, params):
        d = Vector3(0.6, 0.5, 0.3).normalized()
        for u, v in ((1.0, 0.0), (0.0, -1.0), (1.0, 1.0), (0.4, -0.3)):
            r = math.hypot(*square_to_disc(u, v))
            s = spin_from_coefficients(params, d, u, v, _PREC)
            assert s.length() == pytest.approx(r * max_spin_rad_s(params, _PREC))
            assert s.dot(d) == pytest.approx(0.0, abs=1e-9)    # no inert spin along the flight

    def test_max_coefficient_costs_the_max(self, params):
        s = spin_from_coefficients(params, Vector3(1.0, 0.0, 0.0), 0.0, 1.0, _PREC)
        assert spin_cost_factors(params, s, _PREC) == pytest.approx((1.5, 0.8))

    @pytest.mark.parametrize("flip", ["y", "x"])
    def test_mirror_keeps_topspin_negates_sidespin(self, params, flip):
        """Mirroring a kick (a horizontal reflection R) maps its spin
        pseudovector w to -R w; that must equal the spin built from the
        mirrored direction with the SAME topspin and NEGATED sidespin -- the
        rule augmentation, the y-canonical wrapper and the canonical x-mirror
        rely on (ai/action/schema.kick_spin_flip_y_cols)."""
        def refl(w: Vector3) -> Vector3:
            return Vector3(w.x, -w.y, w.z) if flip == "y" else Vector3(-w.x, w.y, w.z)

        d = Vector3(0.7, 0.4, 0.25).normalized()
        t, s = 0.35, -0.6
        w = spin_from_coefficients(params, d, t, s, _PREC)
        mirrored = refl(w) * -1.0
        built = spin_from_coefficients(params, refl(d), t, -s, _PREC)
        assert (mirrored.x, mirrored.y, mirrored.z) == pytest.approx((built.x, built.y, built.z))
