"""
The MCP tools: name, description, JSON input schema, and the session method
each one calls. Units are SI throughout, as on RocketState.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: dict
    call: Callable          # (session, **arguments) -> dict
    read_only: bool = False


def _obj(props: dict = None, required=()) -> dict:
    out = {"type": "object", "properties": props or {}, "additionalProperties": False}
    if required:
        out["required"] = list(required)
    return out


_NUM = {"type": "number"}
_STR = {"type": "string"}


def _settable_help() -> str:
    from ai.tools import _SETTABLE
    return ", ".join(f"{k} ({u})" if u else k for k, (_, u, _) in _SETTABLE.items())


def _settable_names() -> list:
    from ai.tools import _SETTABLE
    return list(_SETTABLE)


def build_tools() -> list:
    from core.monte_carlo_engine import MonteCarloConfig
    mc_defaults = MonteCarloConfig()
    mc_props = {
        "num_simulations": {"type": "integer", "minimum": 1, "maximum": 5000,
                            "description": "Number of flights (default 200)."},
    }
    for name, help_ in (
            ("wind_speed_uncertainty_pct", "σ of wind speed, % of nominal"),
            ("wind_speed_uncertainty_ms", "σ of wind speed, m/s, added in quadrature"),
            ("wind_direction_uncertainty_deg", "σ of wind direction, deg"),
            ("motor_impulse_uncertainty_pct", "σ of motor impulse, %"),
            ("dry_mass_uncertainty_pct", "σ of dry mass, %"),
            ("drag_coeff_uncertainty_pct", "σ of drag coefficient, %"),
            ("launch_angle_uncertainty_deg", "σ of launch angle, deg"),
            ("cg_uncertainty_mm", "σ of CG position, mm"),
            ("min_stability_cal", "failure threshold: minimum stability, cal"),
            ("min_rail_exit_velocity", "failure threshold: rail exit velocity, m/s"),
            ("max_landing_velocity", "failure threshold: touchdown speed, m/s"),
            ("target_apogee", "m above the pad; 0 = the nominal flight's apogee")):
        mc_props[name] = {"type": "number",
                          "description": f"{help_} (default {getattr(mc_defaults, name)})"}

    rules_props = {
        "rule_set": {**_STR, "description": "Built-in rule set name (see list_rule_sets). "
                                            "Default: the first built-in set."},
        "rules_json": {**_STR, "description":
                       "A whole rule set as JSON: {name, source, rules: [{name, quantity, "
                       "comparison ('>=', '<=', 'between'), limit, limit_high, citation}]}. "
                       "Overrides rule_set. Take limits from the competition's current "
                       "rulebook, never from memory."},
        "target_apogee_m": {**_NUM, "description": "Declared target apogee, m above the pad, "
                                                   "for the apogee-error rule."},
    }

    return [
        Tool("open_project",
             "Open a K2 project (.k2, .k2proj, .json) or import an OpenRocket design (.ork). "
             "Replaces the open rocket and drops every result of the previous one.",
             _obj({"path": {**_STR, "description": "Absolute path to the file."}}, ["path"]),
             lambda s, path: s.open_project(path)),
        Tool("load_example_rocket",
             "Open K2's canonical validation rocket: 4 in airframe, 2 m, L1090W motor. "
             "Useful to try the tools without a project file.",
             _obj(), lambda s: s.load_example()),
        Tool("save_project",
             "Save the open rocket (state and design tree) as a .k2 project. Results are "
             "not saved; they are recomputed from the design.",
             _obj({"path": {**_STR, "description": "Destination .k2 path. Omit to "
                                                   "overwrite the opened project file."}}),
             lambda s, path=None: s.save_project(path)),
        Tool("get_design",
             "Summary of the open rocket on the pad: geometry, liftoff mass, CG/CP, static "
             "margin and verdict, zero-lift Cd, motor, launch site and conditions, recovery, "
             "structure, components, and the last flight if any.",
             _obj(), lambda s: s.get_design(), read_only=True),
        Tool("list_components",
             "The design tree's components in order, with type, position from the nose "
             "tip (m), dimensions (m; fin sweep in degrees), mass and material.",
             _obj(), lambda s: s.list_components(), read_only=True),
        Tool("set_parameter",
             "Change one design or launch parameter; returns the new CG, CP and static "
             "margin. In a design-tree rocket, fin and nose parameters edit the first fin "
             "set / the nose cone. Parameters: " + _settable_help(),
             _obj({"name": {"type": "string", "enum": _settable_names()},
                   "value": {"type": ["number", "string"]}}, ["name", "value"]),
             lambda s, name, value: s.set_parameter(name, value)),
        Tool("add_ballast",
             "Add a ballast mass in the nose cone (raises the static margin) or the aft "
             "body tube. Returns the new CG, CP and margin.",
             _obj({"mass_kg": {**_NUM, "exclusiveMinimum": 0},
                   "location": {"type": "string", "enum": ["nose", "tail"],
                                "default": "nose"}}, ["mass_kg"]),
             lambda s, mass_kg, location="nose": s.add_ballast(mass_kg, location)),
        Tool("search_motors",
             "Search the motor catalogue (ThrustCurve.org data, ~1100 motors). All filters "
             "optional; results sorted by total impulse.",
             _obj({"impulse_class": {**_STR, "description": "Letter, e.g. 'L'."},
                   "min_impulse_Ns": _NUM, "max_impulse_Ns": _NUM,
                   "max_diameter_mm": _NUM, "min_avg_thrust_N": _NUM,
                   "manufacturer": _STR,
                   "limit": {"type": "integer", "minimum": 1, "maximum": 30,
                             "default": 10}}),
             lambda s, **kw: s.search_motors(**kw), read_only=True),
        Tool("select_motor",
             "Install a catalogue motor by designation (e.g. 'L1090W'). Uses the measured "
             "thrust curve when it is cached on this machine, else the trapezoid estimate "
             "(the result says which). Single-stage rockets only.",
             _obj({"designation": _STR}, ["designation"]),
             lambda s, designation: s.select_motor(designation)),
        Tool("run_flight",
             "Fly the open rocket to landing on the Simulation tab's 6DOF engine. Returns "
             "the flight summary: apogee, max velocity/Mach/sensed acceleration/q, rail "
             "exit velocity and stability, minimum stability, each canopy's deployment, "
             "descent rates, landing point and drift, warnings, and any abort diagnosis.",
             _obj(), lambda s: s.run_flight()),
        Tool("get_flight_result",
             "The last flight's summary without flying again; says if the design has "
             "changed since.",
             _obj(), lambda s: s.flight_result(), read_only=True),
        Tool("get_flight_series",
             "Time series of the last flight, downsampled. An unknown field name returns "
             "the list of recorded fields.",
             _obj({"fields": {"type": "array", "items": _STR,
                              "description": "Recorded fields, e.g. altitude, velocity, "
                                             "mach_number, acceleration, aoa, "
                                             "dynamic_pressure, stability_margin."},
                   "max_points": {"type": "integer", "minimum": 2, "maximum": 2000,
                                  "default": 200}}),
             lambda s, fields=None, max_points=200: s.flight_series(fields, max_points),
             read_only=True),
        Tool("run_monte_carlo",
             "Dispersion analysis on the batch engine: perturb wind, impulse, mass, drag, "
             "launch angle and CG, fly each case, return apogee statistics, success "
             "probabilities, failure causes and the landing ellipse. About 0.1-1 s per "
             "flight. Staged rockets are refused.",
             _obj(mc_props),
             lambda s, **kw: s.run_monte_carlo(**{"num_simulations": 200, **kw})),
        Tool("export_landing_map",
             "Write the last Monte Carlo run's landing points and ellipses as KML (needs "
             "the launch site's latitude/longitude) or CSV.",
             _obj({"path": _STR, "fmt": {"type": "string", "enum": ["kml", "csv"],
                                         "default": "kml"}}, ["path"]),
             lambda s, path, fmt="kml": s.landing_map(path, fmt)),
        Tool("solve_ballast",
             "Ballast mass that brings the apogee down to a target, flown on the batch "
             "engine. Reports 'unreachable' when the rocket falls short with none, and "
             "warns when the margin drops under min_stability_cal.",
             _obj({"target_apogee_m": {**_NUM, "description": "m above the pad"},
                   "position_m": {**_NUM, "description": "m from the nose tip; default "
                                                         "5 % of the length"},
                   "min_stability_cal": {**_NUM, "default": 1.0}}, ["target_apogee_m"]),
             lambda s, **kw: s.solve_ballast(**kw), read_only=True),
        Tool("solve_airbrake",
             "Airbrake drag area (Cd x A, m^2), deployed from burnout to apogee, that "
             "brings the apogee down to a target (fixed deployment, not closed-loop).",
             _obj({"target_apogee_m": _NUM}, ["target_apogee_m"]),
             lambda s, target_apogee_m: s.solve_airbrake(target_apogee_m), read_only=True),
        Tool("apogee_sensitivity",
             "d(apogee)/d(input) for dry mass, drag, motor impulse, wind speed, launch "
             "angle and pad temperature, by central differences on the batch engine.",
             _obj(), lambda s: s.apogee_sensitivity(), read_only=True),
        Tool("list_rule_sets",
             "Built-in competition rule sets with their rules and limits, the quantities "
             "a rule may test, and the comparisons. The shipped set is a template with "
             "no limits.",
             _obj(), lambda s: s.list_rule_sets(), read_only=True),
        Tool("check_rules",
             "Check the last flight (or every flight of the last Monte Carlo run, with "
             "pass rates) against a rule set. A rule without a limit is 'not evaluated', "
             "never a pass.",
             _obj({**rules_props,
                   "over_monte_carlo": {"type": "boolean", "default": False}}),
             lambda s, **kw: s.check_rules(**kw)),
        Tool("get_readiness",
             "The Readiness board: each analysis (Flight, Monte Carlo, CFD, Structures, "
             "Flutter, Rules, Report) as not run / current / stale with the reason, and "
             "the next step.",
             _obj(), lambda s: s.readiness(), read_only=True),
        Tool("write_report",
             "Write the technical report PDF from the last flight, the rules check and the "
             "last Monte Carlo run. Sections whose analysis was not run say so; results "
             "made for an earlier version of the design are marked out of date.",
             _obj({"path": {**_STR, "description": "Destination .pdf path."},
                   **rules_props}, ["path"]),
             lambda s, path, **kw: s.write_report(path, **kw)),
    ]
