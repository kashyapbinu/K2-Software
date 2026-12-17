"""
One K2 project held open by the MCP server, and the operations its tools run.

Everything here calls the same code the app calls: the project file goes
through ``core.project_manager``, the design tree reaches the state through
``core.staging.assembly_state_fields`` (the Design tab's sync), a catalogue
motor through ``core.motor_catalog``, a flight through the interactive
``SimulationEngine`` (the Simulation tab's engine, pumped by hand as
``validation.sim.headless_runner`` does), Monte Carlo through
``MonteCarloEngine``, and the report through ``core.technical_report``. No
physics or default lives in this module.

The session is single-threaded and owns a ``QCoreApplication`` (the engines
are QObjects); no window is ever made.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

os.environ.setdefault("QT_API", "pyqt6")
os.environ.setdefault("MPLBACKEND", "Agg")


class ToolError(Exception):
    """A request the session cannot carry out; the message goes to the client."""


def _ensure_qapp():
    from PyQt6.QtCore import QCoreApplication
    return QCoreApplication.instance() or QCoreApplication([])


def _r(v, nd=3):
    """Round a number for the client; None for missing or non-finite."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


class K2Session:
    # Interactive-engine flight caps, the Simulation tab's own limits.
    MAX_SIM_TIME_S = 3600.0
    MAX_STEPS = 2_000_000

    def __init__(self):
        self._app = _ensure_qapp()
        from core.rocket_state import RocketStateEngine
        from core.simulation_engine import SimulationEngine
        self.engine = RocketStateEngine()
        self.sim = SimulationEngine(self.engine)
        self.assembly = None
        self.path: Optional[Path] = None
        self.mc_results = None
        self._catalog = None
        self._sim_failure = None
        self.sim.sim_failed.connect(self._on_sim_failed)

    @property
    def state(self):
        return self.engine.state

    def _on_sim_failed(self, title, detail):
        self._sim_failure = {"title": title, "detail": detail}

    # ── Project ─────────────────────────────────────────────────────────

    def _install(self, state, assembly):
        """Make (state, assembly) the open rocket, as the app's Open does:
        every result of the previous rocket goes with it."""
        self.mc_results = None
        self._sim_failure = None
        # A rocket without a design tree has its CP and fins estimated from
        # the flat fields; _sync_design turns that off when there is a tree.
        # Left off from a previous .ork, the example rocket kept cp = 0 and
        # read a -10 cal margin after any edit.
        self.engine.auto_estimate_properties = assembly is None
        self.engine.set_state(state)
        self._set_assembly(assembly)

    def _set_assembly(self, assembly):
        self.assembly = assembly
        self.engine._assembly = assembly          # the flight's inertia reads it
        if assembly is not None:
            self._sync_design()

    def _sync_design(self):
        """Push the design tree to the state (the Design tab's sync)."""
        from core.staging import assembly_state_fields
        self.engine.auto_estimate_properties = False
        self.engine.update(**assembly_state_fields(self.assembly))

    def open_project(self, path: str) -> dict:
        p = Path(path).expanduser()
        if not p.is_file():
            raise ToolError(f"no such file: {p}")
        if p.suffix.lower() == ".ork":
            from core.rocket_state import RocketState
            from import_export.ork_importer import import_ork
            try:
                asm = import_ork(str(p))
            except Exception as exc:
                raise ToolError(f"OpenRocket import failed: {exc}") from exc
            self._install(RocketState(), asm)
            self.path = None          # an import is not a K2 project file yet
        else:
            from core.project_manager import load_project
            state, asm = load_project(str(p))
            if state is None:
                raise ToolError(f"could not read K2 project {p} (see the server log)")
            self._install(state, asm)
            self.path = p
        out = {"opened": str(p), "rocket": self.state.name,
               "design_tree": self.assembly is not None}
        if self.state.motor_designation == "None" and not self.state.stages_config:
            out["note"] = "No motor installed: use search_motors and select_motor."
        return out

    def load_example(self) -> dict:
        """The canonical validation rocket (4 in airframe, L1090W)."""
        from validation.cases.rocket_canonical import canonical_state
        self._install(canonical_state(), None)
        self.path = None
        return {"opened": "example", "rocket": self.state.name}

    def save_project(self, path: Optional[str] = None) -> dict:
        from core.project_manager import save_project
        self._require_rocket()        # an empty state is not a project
        target = Path(path).expanduser() if path else self.path
        if target is None:
            raise ToolError("no path given and the open rocket has no project file")
        if target.suffix.lower() not in (".k2", ".json"):
            target = target.with_suffix(".k2")
        if not save_project(self.state, str(target), self.assembly):
            raise ToolError(f"save failed: {target} (see the server log)")
        self.path = target
        return {"saved": str(target)}

    # ── Design ──────────────────────────────────────────────────────────

    def _require_rocket(self):
        s = self.state
        if not (s.length > 0 and s.diameter > 0):
            raise ToolError("no rocket open: use open_project or load_example_rocket")

    def stability(self) -> dict:
        s = self.state
        margin = s.pad_stability_margin()
        return {"cg_m": _r(s.liftoff_cg(), 4), "cp_m": _r(s.cp, 4),
                "stability_margin_cal": _r(margin, 3) if margin is not None else None}

    def get_design(self) -> dict:
        from ai.context import summarize_state
        out = summarize_state(self.state, self.assembly, self.sim.summary)
        out["project_file"] = str(self.path) if self.path else None
        out["design_tree"] = self.assembly is not None
        return out

    def set_parameter(self, name: str, value) -> dict:
        # The parameter table is the AI assistant's (one list of what may be
        # set, with its unit and where it lives in a design tree).
        from ai.tools import _ASSEMBLY_ROUTE, _SETTABLE
        self._require_rocket()
        if name not in _SETTABLE:
            raise ToolError(f"'{name}' is not settable; settable: {', '.join(_SETTABLE)}")
        key, unit, conv = _SETTABLE[name]
        try:
            v = conv(value)
        except (TypeError, ValueError):
            raise ToolError(f"cannot convert {value!r} for {name} ({unit})")

        route = _ASSEMBLY_ROUTE.get(name)
        if self.assembly is not None and route is not None:
            from core.components import NoseCone, TrapezoidalFinSet
            cls, attr, to_comp = route
            kind = {"fin": TrapezoidalFinSet, "nose": NoseCone}[cls]
            comp = next((c for c in self.assembly.all_components()
                         if isinstance(c, kind)), None)
            if comp is None:
                raise ToolError(f"the design has no {cls} component to edit")
            old = getattr(comp, attr)
            setattr(comp, attr, to_comp(value))
            self._sync_design()
            return {"changed": name, "component": comp.name, "from": old,
                    "to": getattr(comp, attr), "unit": unit, **self.stability()}
        if self.assembly is not None and name in ("length", "diameter", "fin_position",
                                                  "dry_mass"):
            raise ToolError(f"'{name}' follows from the design tree; edit the components "
                            f"in the app, or use add_ballast for mass")
        old = getattr(self.state, key)
        self.engine.update(**{key: v})
        if name == "fin_sweep_deg":   # radians on the state, degrees to the client
            old, v = math.degrees(old), math.degrees(v)
        return {"changed": name, "from": old, "to": v, "unit": unit, **self.stability()}

    def add_ballast(self, mass_kg: float, location: str = "nose") -> dict:
        self._require_rocket()
        m = float(mass_kg)
        if not (m > 0 and math.isfinite(m)):
            raise ToolError("mass_kg must be a positive number")
        if location not in ("nose", "tail"):
            raise ToolError("location must be 'nose' or 'tail'")
        s = self.state
        if self.assembly is None:
            # Same placement as the AI assistant's add_mass in state-only mode.
            pos = 0.05 * s.length if location == "nose" else 0.95 * s.length
            total = s.dry_mass + m
            new_cg = (s.dry_mass * s.dry_cg + m * pos) / total if total > 0 else s.dry_cg
            self.engine.update(dry_mass=total, dry_cg=new_cg)
            return {"added_kg": m, "at_m_from_nose": _r(pos), **self.stability()}
        from core.components import add_ballast
        try:
            mc = add_ballast(self.assembly, m, location)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        self._sync_design()
        return {"added_kg": m, "component": mc.name, "parent": mc.parent.name,
                "at_m_from_nose": _r(mc.cg_position()), **self.stability()}

    def list_components(self) -> dict:
        if self.assembly is None:
            return {"design_tree": False, "components": [],
                    "note": "This rocket has no design tree (flat parameters only)."}
        out = []
        for c in self.assembly.all_components():
            row = {"name": c.name, "type": type(c).__name__}
            for attr in ("_position", "length", "outer_diameter", "height", "root_chord",
                         "tip_chord", "sweep_angle", "thickness", "fin_count", "shape",
                         "mass", "material"):
                v = getattr(c, attr, None)
                if v is None or callable(v):
                    continue
                key = "position_m" if attr == "_position" else attr
                if attr == "sweep_angle":
                    key = "sweep_angle_deg"
                row[key] = _r(v, 4) if isinstance(v, (int, float)) and not isinstance(v, bool) \
                    else (getattr(v, "name", None) or str(v))
            out.append(row)
        return {"design_tree": True, "components": out}

    # ── Motor ───────────────────────────────────────────────────────────

    def catalog(self) -> list:
        if self._catalog is None:
            from core.motor_catalog import load_catalog
            self._catalog = load_catalog()
        return self._catalog

    def search_motors(self, **filters) -> dict:
        from core.motor_catalog import search_motors
        return search_motors(self.catalog(), **filters)

    def select_motor(self, designation: str) -> dict:
        from core.motor_catalog import find_motor, motor_state_fields
        self._require_rocket()
        if self.state.stages_config:
            raise ToolError("this is a staged rocket: each stage's motor is set in the "
                            "app's Propulsion tab")
        m = find_motor(self.catalog(), designation)
        if m is None:
            raise ToolError(f"no motor '{designation}' in the catalogue")
        self.engine.update(**motor_state_fields(m))
        # The measured curve when it is cached on this machine. The app also
        # fetches missing curves from ThrustCurve.org; the server stays
        # offline and flies the trapezoid, and says so.
        curve_source = "estimated (trapezoid)"
        try:
            from data.thrust_curves import load_cached
            cached = load_cached(m.get("motor_id", ""), m["total_impulse"])
        except Exception:
            cached = None
        if cached:
            self.engine.update(custom_thrust_curve=[list(p) for p in cached])
            curve_source = "measured (ThrustCurve.org, cached)"
        s = self.state
        liftoff = s.liftoff_mass()
        return {"installed": m["designation"], "manufacturer": m.get("manufacturer"),
                "total_impulse_Ns": m["total_impulse"], "avg_thrust_N": m["avg_thrust"],
                "burn_time_s": m["burn_time"], "thrust_curve": curve_source,
                "thrust_to_weight": _r(s.liftoff_avg_thrust() / (liftoff * 9.80665), 2)
                if liftoff > 0 else None,
                **self.stability()}

    # ── Flight ──────────────────────────────────────────────────────────

    def run_flight(self) -> dict:
        """One flight on the Simulation tab's engine, to landing."""
        self._require_rocket()
        s = self.state
        if s.motor_designation == "None" and not s.stages_config:
            raise ToolError("no motor installed: use select_motor first")
        # Back on the pad first: a previous flight leaves the state burnt out.
        self.engine.reset_flight()
        self._sim_failure = None
        self.sim.start()
        if not self.sim._running and self.sim.summary is None:
            detail = (self._sim_failure or {}).get("detail", "the engine refused to start")
            raise ToolError(f"flight did not start: {detail}")
        steps = 0
        while self.sim._running and steps < self.MAX_STEPS:
            self.sim._step()
            steps += 1
            if self.state.sim_time >= self.MAX_SIM_TIME_S:
                self.sim.stop()
                break
        return self.flight_result()

    def flight_result(self) -> dict:
        summary = self.sim.summary
        if summary is None:
            raise ToolError("no flight yet: use run_flight")
        out = {k: (_r(v) if isinstance(v, float) else v)
               for k, v in summary.to_dict().items()}
        out["units"] = ("SI: m, m/s, m/s^2 (sensed), Pa, s, N; stability in calibers; "
                        "landing_x north, landing_y east of the pad")
        if self._sim_failure:
            out["abort"] = self._sim_failure
        stale = self._stale().get("flight")
        if stale:
            out["out_of_date"] = stale
        return out

    def flight_series(self, fields=None, max_points: int = 200) -> dict:
        hist = self.sim.history
        if self.sim.summary is None or not hist.count:
            raise ToolError("no flight yet: use run_flight")
        available = hist.fields
        fields = list(fields or ["altitude", "velocity", "mach_number"])
        unknown = [f for f in fields if f not in available]
        if unknown:
            raise ToolError(f"unknown field(s) {unknown}; recorded: {', '.join(available)}")
        n = max(2, min(int(max_points or 200), 2000))
        times = hist.get_values("time")
        stride = max(1, math.ceil(len(times) / n))
        idx = list(range(0, len(times), stride))
        if idx[-1] != len(times) - 1:
            idx.append(len(times) - 1)
        out = {"time": [_r(times[i], 3) for i in idx]}
        for f in fields:
            vals = hist.get_values(f)
            out[f] = [vals[i] if isinstance(vals[i], str) else _r(vals[i], 4) for i in idx]
        return {"points": len(idx), "of": len(times), "series": out}

    # ── Monte Carlo ─────────────────────────────────────────────────────

    def run_monte_carlo(self, **params) -> dict:
        from PyQt6.QtCore import QEventLoop
        from core.monte_carlo_engine import (MonteCarloConfig, MonteCarloEngine,
                                             landing_dispersion)
        self._require_rocket()
        cfg = MonteCarloConfig()
        for k, v in params.items():
            if v is None:
                continue
            if not hasattr(cfg, k):
                raise ToolError(f"unknown Monte Carlo setting '{k}'")
            setattr(cfg, k, type(getattr(cfg, k))(v))
        if not 1 <= cfg.num_simulations <= 5000:
            raise ToolError("num_simulations must be between 1 and 5000")
        # The state on the pad, as the Monte Carlo tab reads it.
        if self.sim.summary is not None or self.state.sim_phase not in ("Pre-Launch", ""):
            self.engine.reset_flight()

        mc = MonteCarloEngine(self.engine)
        loop = QEventLoop()
        box = {}
        mc.analysis_finished.connect(lambda r: (box.setdefault("ok", r), loop.quit()))
        mc.analysis_failed.connect(lambda e: (box.setdefault("err", e), loop.quit()))
        mc.analysis_cancelled.connect(lambda: (box.setdefault("err", "cancelled"), loop.quit()))
        mc.start(cfg)
        if not mc.is_running and not box:
            raise ToolError("Monte Carlo did not start")
        self.engine.analysis_started("monte_carlo")
        if not box:
            loop.exec()
        if "err" in box:
            self.engine.analysis_abandoned("monte_carlo")
            raise ToolError(f"Monte Carlo failed: {box['err']}")
        r = box["ok"]
        self.mc_results = r
        self.engine.analysis_done(
            "monte_carlo",
            f"{len(r.runs)} runs, apogee {r.apogee_mean:,.0f} ± {r.apogee_std:,.0f} m")

        out = {
            "runs": len(r.runs), "valid": r.n_valid, "outliers": r.n_outliers,
            "physics_invalid": r.n_physics_invalid, "no_landing": r.n_no_landing,
            "unstable": r.n_unstable,
            "apogee_m": {"mean": _r(r.apogee_mean, 1), "std": _r(r.apogee_std, 1),
                         "min": _r(r.apogee_min, 1), "max": _r(r.apogee_max, 1),
                         "ci95": [_r(x, 1) for x in r.apogee_ci_95],
                         "percentiles": {str(k): _r(v, 1)
                                         for k, v in (r.apogee_percentiles or {}).items()}},
            "max_velocity_m_s": {"mean": _r(r.velocity_mean, 1), "std": _r(r.velocity_std, 1)},
            "max_mach": {"mean": _r(r.mach_mean, 3), "std": _r(r.mach_std, 3)},
            "rail_exit_velocity_m_s": {"mean": _r(r.rail_exit_velocity_mean, 2),
                                       "std": _r(r.rail_exit_velocity_std, 2)},
            "landing_distance_m": {"mean": _r(r.landing_distance_mean, 1),
                                   "std": _r(r.landing_distance_std, 1),
                                   "max": _r(r.landing_distance_max, 1)},
            "probabilities_pct": {"success": _r(r.success_percentage, 1),
                                  "safe_recovery": _r(r.prob_safe_recovery * 100, 1),
                                  "target_altitude": _r(r.prob_target_altitude * 100, 1),
                                  "mission_success": _r(r.mission_success_probability * 100, 1)},
            "failure_breakdown": dict(r.failure_breakdown or {}),
        }
        d = landing_dispersion(r)
        if d is not None:
            out["landing_ellipse"] = {
                "points": d.n,
                "mean_north_m": _r(d.mean_north, 1), "mean_east_m": _r(d.mean_east, 1),
                "major_axis_bearing_deg": _r(d.major_bearing, 1),
                **{f"semi_axes_{k}sigma_m": [_r(a, 1) for a in d.axes(k)] for k in (1, 2, 3)},
            }
        return out

    def landing_map(self, path: str, fmt: str = "kml") -> dict:
        from core.landing_map import LandingSet, to_csv, to_kml
        from core.monte_carlo_engine import landing_points
        if self.mc_results is None:
            raise ToolError("no Monte Carlo run yet: use run_monte_carlo")
        s = self.state
        if fmt == "kml" and not (s.launch_latitude or s.launch_longitude):
            raise ToolError("the launch site has no latitude/longitude; KML needs one "
                            "(use fmt='csv' for north/east offsets)")
        ls = LandingSet(site_name=s.launch_site_name or s.name,
                        lat0=s.launch_latitude, lon0=s.launch_longitude,
                        pad_altitude=s.launch_altitude,
                        landings=landing_points(self.mc_results))
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(to_kml(ls) if fmt == "kml" else to_csv(ls), encoding="utf-8")
        return {"written": str(p), "landings": len(ls.landings)}

    # ── Target apogee ───────────────────────────────────────────────────

    def _batch_config(self):
        from core.batch_simulation import BatchSimConfig, config_problems
        self._require_rocket()
        try:
            cfg = BatchSimConfig.from_rocket_state(self.state)
        except ValueError as exc:      # StagedRocketNotSupported, and its kin
            raise ToolError(str(exc)) from exc
        problems = config_problems(cfg)
        if problems:
            raise ToolError("cannot fly this rocket: " + "; ".join(problems))
        return cfg

    @staticmethod
    def _solution(sol) -> dict:
        from dataclasses import asdict
        return {k: (_r(v, 4) if isinstance(v, float) else v) for k, v in asdict(sol).items()}

    def solve_ballast(self, target_apogee_m: float, position_m: Optional[float] = None,
                      min_stability_cal: float = 1.0) -> dict:
        from core.apogee_tools import solve_ballast
        cfg = self._batch_config()
        pos = float(position_m) if position_m is not None else 0.05 * self.state.length
        out = self._solution(solve_ballast(cfg, float(target_apogee_m), pos,
                                           float(min_stability_cal)))
        out["value_unit"] = "kg"
        out["position_m"] = _r(pos)
        return out

    def solve_airbrake(self, target_apogee_m: float) -> dict:
        from core.apogee_tools import solve_airbrake
        out = self._solution(solve_airbrake(self._batch_config(), float(target_apogee_m)))
        out["value_unit"] = "m^2 (Cd x A), deployed from burnout to apogee"
        return out

    def apogee_sensitivity(self) -> dict:
        from dataclasses import asdict
        from core.apogee_tools import apogee_sensitivity
        rows = apogee_sensitivity(self._batch_config())
        return {"sensitivities": [{k: (_r(v, 4) if isinstance(v, float) else v)
                                   for k, v in asdict(x).items()} for x in rows],
                "per_unit": "metres of apogee per unit of the input"}

    # ── Rules, readiness, report ────────────────────────────────────────

    def _rule_set(self, name: Optional[str], rules_json: Optional[str]):
        import json
        from core import rules as R
        if rules_json:
            try:
                return R.RuleSet.from_dict(json.loads(rules_json))
            except (ValueError, AttributeError, TypeError) as exc:
                raise ToolError(f"rules_json is not a rule set: {exc}") from exc
        sets = R.builtin_rule_sets()
        if not sets:
            raise ToolError("no built-in rule sets found")
        if not name:
            return sets[0]
        for rs in sets:
            if rs.name.lower() == str(name).lower():
                return rs
        raise ToolError(f"no rule set '{name}'; built in: {', '.join(r.name for r in sets)}")

    def list_rule_sets(self) -> dict:
        from core import rules as R
        return {"rule_sets": [{"name": rs.name, "source": rs.source,
                               "confirmed": rs.confirmed, "notes": rs.notes,
                               "rules": [{"name": r.name, "quantity": r.quantity,
                                          "comparison": r.comparison, "limit": r.limit,
                                          "limit_high": r.limit_high} for r in rs.rules]}
                              for rs in R.builtin_rule_sets()],
                "quantities": {k: {"label": q.label, "unit": q.unit, "help": q.help}
                               for k, q in R.QUANTITIES.items()},
                "comparisons": list(R.COMPARISONS)}

    def check_rules(self, rule_set: Optional[str] = None, rules_json: Optional[str] = None,
                    target_apogee_m: float = 0.0, over_monte_carlo: bool = False) -> dict:
        from core import rules as R
        from core.monte_carlo_engine import run_summaries
        rs = self._rule_set(rule_set, rules_json)
        if over_monte_carlo:
            if self.mc_results is None:
                raise ToolError("no Monte Carlo run yet: use run_monte_carlo")
            flights = run_summaries(self.mc_results)
        else:
            if self.sim.summary is None:
                raise ToolError("no flight yet: use run_flight")
            flights = self.sim.summary
        ctx = R.context_from_state(self.state, float(target_apogee_m or 0.0))
        results = R.evaluate_all(rs, flights, ctx)
        def unit(q):
            return R.QUANTITIES[q].unit if q in R.QUANTITIES else None
        rows = [{"rule": res.rule.name, "quantity": res.rule.quantity,
                 "comparison": res.rule.comparison, "limit": res.rule.limit,
                 "limit_high": res.rule.limit_high, "unit": unit(res.rule.quantity),
                 "citation": res.rule.citation,
                 "status": res.status, "value": _r(res.value, 4),
                 "margin": _r(res.margin, 4),
                 "pass_rate": _r(res.pass_rate, 4) if over_monte_carlo else None,
                 "note": res.note} for res in results]
        judged = [r for r in results if r.status in (R.PASS, R.FAIL)]
        if judged and not over_monte_carlo and self.sim.summary.final_phase == "Landed":
            passed = sum(1 for r in judged if r.status == R.PASS)
            self.engine.analysis_done("rules", f"{passed} of {len(judged)} rules pass",
                                      verdict=passed == len(judged))
        out = {"rule_set": rs.name, "results": rows}
        if not judged:
            out["note"] = ("No rule in this set has a limit, so nothing was judged. "
                           "Pass rules_json with limits from your competition's rulebook.")
        return out

    def _stale(self) -> dict:
        from core.readiness import STALE
        return {st.stage.key: st.reason for st in self.engine.readiness.all(self.state)
                if st.status == STALE}

    def readiness(self) -> dict:
        rows = []
        for st in self.engine.readiness.all(self.state):
            rows.append({"stage": st.stage.title, "key": st.stage.key, "status": st.status,
                         "running": st.running, "headline": st.headline,
                         "verdict": st.verdict, "reason": st.reason})
        return {"stages": rows, "next_step": self.engine.readiness.next_step(self.state)}

    def write_report(self, path: str, rule_set: Optional[str] = None,
                     rules_json: Optional[str] = None,
                     target_apogee_m: float = 0.0) -> dict:
        from core import rules as R
        from core.monte_carlo_engine import landing_dispersion, landing_points
        from core.technical_report import build_content, render_pdf
        self._require_rocket()
        summary = self.sim.summary
        rule_results, rs = None, None
        if summary is not None:
            rs = self._rule_set(rule_set, rules_json)
            rule_results = R.evaluate_all(
                rs, summary, R.context_from_state(self.state, float(target_apogee_m or 0.0)))
        kw = dict(history=self.sim.history if summary is not None else None,
                  rule_results=rule_results, rule_set=rs,
                  out_of_date=self._stale())
        if self.mc_results is not None:
            kw["dispersion"] = landing_dispersion(self.mc_results)
            kw["landings"] = landing_points(self.mc_results)
        if getattr(self.state, "flutter_speed", 0.0) > 0:
            kw["margins"] = {"flutter_speed": self.state.flutter_speed}
        rep = build_content(self.state, summary, **kw)
        p = Path(path).expanduser()
        if p.suffix.lower() != ".pdf":
            p = p.with_suffix(".pdf")
        p.parent.mkdir(parents=True, exist_ok=True)
        render_pdf(rep, str(p))
        self.engine.analysis_done("report", p.name)
        return {"written": str(p), "sections": [s.title for s in rep.sections],
                "warnings": rep.warnings, "out_of_date": kw["out_of_date"] or None}
