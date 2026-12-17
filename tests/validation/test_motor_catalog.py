"""
One way a catalogue motor becomes state fields (core.motor_catalog), shared
by the Propulsion tab, the AI assistant and the MCP server.
"""
import pytest

from core.motor_catalog import (find_motor, motor_state_fields, sanitized_masses,
                                search_motors)


def test_a_hybrid_with_only_its_fuel_listed_flies_an_effective_propellant_mass():
    hybrid = {"designation": "H999X", "total_impulse": 300.0, "avg_thrust": 100.0,
              "burn_time": 3.0, "propellant_mass": 0.02, "total_mass": 0.6}
    prop, dry = sanitized_masses(hybrid)
    assert prop == pytest.approx(300.0 / (9.81 * 200.0))
    fields = motor_state_fields(hybrid)
    assert fields["propellant_mass"] == fields["propellant_mass_initial"] == prop
    assert fields["motor_dry_mass"] == pytest.approx(0.6 - prop)
    assert fields["custom_thrust_curve"] == []


def test_motor_search_filters_and_sorts_by_impulse():
    cat = [{"designation": d, "class": c, "total_impulse": i, "diameter": dia,
            "avg_thrust": 100.0} for d, c, i, dia in (
        ("B", "L", 3000.0, 0.054), ("A", "L", 2600.0, 0.054),
        ("C", "L", 2700.0, 0.075), ("D", "K", 1500.0, 0.054))]
    out = search_motors(cat, impulse_class="l", max_diameter_mm=54)
    assert out["matches"] == 2
    assert [m["designation"] for m in out["motors"]] == ["A", "B"]


def test_a_designation_is_found_exactly_before_by_substring():
    cat = [{"designation": "L1090W-P"}, {"designation": "L1090W"}]
    assert find_motor(cat, "l1090w")["designation"] == "L1090W"
    assert find_motor(cat, "1090W-")["designation"] == "L1090W-P"
    assert find_motor(cat, "") is None
