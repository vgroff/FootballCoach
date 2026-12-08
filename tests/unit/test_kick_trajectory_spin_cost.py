"""The UI kick preview charges spin the same pace / aim cost as the engine
(engine/kicking.spin_cost_factors, single source)."""
import pytest

from footballcoach.engine.kicking import KickingParams, max_spin_rad_s, spin_cost_factors
from footballcoach.mathutils import Vector3
from footballcoach.ui.kick_trajectory import compute_error_sigma, compute_speed_mps


@pytest.mark.parametrize("fraction", [0.0, 0.3, 0.5, 1.0])
def test_preview_speed_and_sigma_match_engine_spin_cost(fraction):
    params = KickingParams.from_config()
    precision = 0.7
    spin = Vector3(0.0, 0.0, fraction * max_spin_rad_s(params, precision))
    sigma_mult, speed_mult = spin_cost_factors(params, spin, precision)

    base_speed = compute_speed_mps(0.7, 1.0, kick_precision=precision)
    base_sigma = compute_error_sigma(precision, 1.0)
    assert compute_speed_mps(0.7, 1.0, spin=spin, kick_precision=precision) == pytest.approx(base_speed * speed_mult)
    assert compute_error_sigma(precision, 1.0, spin=spin) == pytest.approx(base_sigma * sigma_mult)


def test_preview_zero_spin_unchanged():
    assert compute_speed_mps(0.7, 0.8, spin=Vector3.zero(), kick_precision=0.7) == compute_speed_mps(0.7, 0.8)
    assert compute_error_sigma(0.7, 0.8, spin=Vector3.zero()) == compute_error_sigma(0.7, 0.8)
