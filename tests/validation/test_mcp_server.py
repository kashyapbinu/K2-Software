"""
The MCP server (k2mcp) flies the rocket the app flies.

The server opens a project, edits it and analyses it without a window, so
every step must go through the code the app uses: the Design tab's sync
(core.staging.assembly_state_fields), the Propulsion tab's motor install
(core.motor_catalog), the Simulation tab's engine. These tests hold it to
that, and check the stdio protocol itself (stdout carries JSON-RPC and
nothing else), from source and through the app's `--mcp` flag.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.components import MassComponent
from core.project_manager import save_project
from core.rocket_state import RocketStateEngine
from core.staging import assembly_state_fields
from validation.cases.rocket_canonical import MOTOR, canonical_assembly, canonical_state
from validation.sim.headless_runner import _ensure_qapp, run_flight

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def session():
    from k2mcp.session import K2Session
    return K2Session()


def _canonical_project(tmp_path) -> Path:
    """The canonical design tree with its motor, saved as a .k2 file."""
    _ensure_qapp()
    asm = canonical_assembly()
    eng = RocketStateEngine()
    eng.auto_estimate_properties = False
    eng.update(**assembly_state_fields(asm))
    eng.update(motor_designation=MOTOR["designation"],
               motor_avg_thrust=MOTOR["avg_thrust"],
               motor_max_thrust=MOTOR["max_thrust"],
               motor_total_impulse=MOTOR["total_impulse"],
               motor_burn_time=MOTOR["burn_time"],
               propellant_mass=MOTOR["propellant_mass"],
               propellant_mass_initial=MOTOR["propellant_mass"])
    p = tmp_path / "canonical.k2"
    assert save_project(eng.state, str(p), asm)
    return p


# ── Ballast (placement itself: test_ballast.py) ────────────────────────────

def test_ballast_survives_a_save_and_reopen(tmp_path, session):
    p = _canonical_project(tmp_path)
    session.open_project(str(p))
    before = session.state.liftoff_cg()
    session.add_ballast(0.3, "tail")
    moved = session.state.liftoff_cg()
    assert moved > before
    session.save_project(str(p))
    session.open_project(str(p))
    assert session.state.liftoff_cg() == pytest.approx(moved)
    assert any(isinstance(c, MassComponent) for c in session.assembly.all_components())


# ── Session: the same rocket as the app ────────────────────────────────────

def test_an_opened_design_carries_the_fields_the_design_tab_pushes(tmp_path, session):
    p = _canonical_project(tmp_path)
    session.open_project(str(p))
    want = assembly_state_fields(canonical_assembly())
    # cg is pushed as the airframe's and recomputed with the motor in it by
    # the state engine (RocketStateEngine._recompute_derived), here as in the app.
    want.pop("cg")
    for key, value in want.items():
        got = getattr(session.state, key)
        if isinstance(value, float):
            assert got == pytest.approx(value), key
        else:
            assert got == value, key
    assert session.engine.auto_estimate_properties is False
    assert session.engine._assembly is session.assembly


@pytest.mark.sim
def test_a_flight_through_the_server_is_the_simulation_tabs_flight(session):
    session.load_example()
    got = session.run_flight()
    want = run_flight(canonical_state()).summary
    assert got["final_phase"] == "Landed"
    flown = session.sim.summary
    assert flown.apogee == pytest.approx(want.apogee, rel=1e-9)
    assert flown.rail_exit_velocity == pytest.approx(want.rail_exit_velocity, rel=1e-9)
    # What the client is told is that flight, rounded for reading.
    assert got["apogee"] == pytest.approx(want.apogee, abs=1e-3)


@pytest.mark.sim
def test_flying_twice_starts_from_the_pad_both_times(session):
    session.load_example()
    first = session.run_flight()["apogee"]
    assert session.state.propellant_mass < 0.01 * MOTOR["propellant_mass"]   # burnt out
    assert session.run_flight()["apogee"] == pytest.approx(first, rel=1e-9)


@pytest.mark.sim
def test_a_flight_is_reported_out_of_date_after_the_design_changes(session):
    session.load_example()
    session.run_flight()
    assert "out_of_date" not in session.flight_result()
    session.set_parameter("fin_span", 0.10)
    assert "geometry" in session.flight_result()["out_of_date"].lower()


def test_fin_sweep_is_given_in_degrees_and_stored_in_radians(session):
    import math
    session.load_example()
    out = session.set_parameter("fin_sweep_deg", 45)
    assert out["to"] == pytest.approx(45.0)
    assert session.state.fin_sweep_angle == pytest.approx(math.radians(45.0))


def test_the_example_rocket_has_its_cp_after_a_design_tree_rocket_was_open(tmp_path, session):
    from k2mcp.session import K2Session
    fresh = K2Session()
    fresh.load_example()
    want = fresh.stability()
    session.open_project(str(_canonical_project(tmp_path)))
    session.load_example()
    assert session.engine.auto_estimate_properties is True
    assert session.stability() == want
    assert session.state.cp > 0


def test_a_design_tree_rocket_refuses_flat_length_edits(tmp_path, session):
    from k2mcp.session import ToolError
    session.open_project(str(_canonical_project(tmp_path)))
    with pytest.raises(ToolError, match="design tree"):
        session.set_parameter("length", 3.0)


@pytest.mark.sim
def test_monte_carlo_rules_and_report_run_headless(tmp_path, session):
    session.load_example()
    session.run_flight()
    mc = session.run_monte_carlo(num_simulations=8)
    assert mc["runs"] == 8 and mc["apogee_m"]["mean"] > 0
    rules = json.dumps({"name": "Test", "rules": [
        {"name": "Rail exit", "quantity": "rail_exit_velocity", "comparison": ">=",
         "limit": 1.0}]})
    out = session.check_rules(rules_json=rules, over_monte_carlo=True)
    assert out["results"][0]["status"] == "pass"
    assert out["results"][0]["pass_rate"] == 1.0
    rep = session.write_report(str(tmp_path / "r"), rules_json=rules)
    assert Path(rep["written"]).suffix == ".pdf" and Path(rep["written"]).stat().st_size > 0
    assert "Landing dispersion (Monte Carlo)" in rep["sections"]


# ── Protocol ───────────────────────────────────────────────────────────────

def _rpc(i, method, params=None):
    m = {"jsonrpc": "2.0", "id": i, "method": method}
    if params is not None:
        m["params"] = params
    return json.dumps(m)


def test_the_server_speaks_json_rpc_on_stdout_and_nothing_else():
    lines = [
        _rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                               "clientInfo": {"name": "test", "version": "0"}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        _rpc(2, "tools/list"),
        _rpc(3, "tools/call", {"name": "load_example_rocket", "arguments": {}}),
        _rpc(4, "tools/call", {"name": "get_design", "arguments": {}}),
        _rpc(5, "tools/call", {"name": "get_design", "arguments": {"x": 1}}),
        _rpc(6, "tools/call", {"name": "no_such_tool", "arguments": {}}),
        _rpc(7, "no/such/method"),
        "this is not json",
    ]
    env = dict(os.environ, QT_API="pyqt6")
    p = subprocess.run([sys.executable, "-m", "k2mcp"], cwd=ROOT, env=env,
                       input=("\n".join(lines) + "\n").encode(), capture_output=True,
                       timeout=180)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-2000:]
    replies = [json.loads(l) for l in p.stdout.decode("utf-8").splitlines()]
    by_id = {r.get("id"): r for r in replies}
    # One reply per request; none for the notification.
    assert len(replies) == 8

    assert by_id[1]["result"]["protocolVersion"] == "2025-06-18"
    assert by_id[1]["result"]["serverInfo"]["name"] == "k2-aerosim"
    names = {t["name"] for t in by_id[2]["result"]["tools"]}
    assert {"open_project", "run_flight", "run_monte_carlo", "write_report"} <= names
    for t in by_id[2]["result"]["tools"]:
        assert t["inputSchema"]["type"] == "object"

    assert by_id[3]["result"]["isError"] is False
    design = by_id[4]["result"]["structuredContent"]
    assert design["mass_and_stability"]["stability_margin_cal"] == pytest.approx(5.3, abs=0.01)
    assert json.loads(by_id[4]["result"]["content"][0]["text"]) == design

    assert by_id[5]["result"]["isError"] is True
    assert by_id[6]["error"]["code"] == -32602
    assert by_id[7]["error"]["code"] == -32601
    assert by_id[None]["error"]["code"] == -32700


def test_the_app_entry_point_serves_mcp_with_the_mcp_flag():
    # `K2.exe --mcp` in an installed copy; main.py from source. The app's own
    # logging writes to stdout, so the flag has to be taken before main().
    lines = [
        _rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                               "clientInfo": {"name": "test", "version": "0"}}),
        _rpc(2, "tools/call", {"name": "load_example_rocket", "arguments": {}}),
    ]
    env = dict(os.environ, QT_API="pyqt6")
    p = subprocess.run([sys.executable, "main.py", "--mcp"], cwd=ROOT, env=env,
                       input=("\n".join(lines) + "\n").encode(), capture_output=True,
                       timeout=180)
    assert p.returncode == 0, p.stderr.decode(errors="replace")[-2000:]
    replies = [json.loads(l) for l in p.stdout.decode("utf-8").splitlines()]
    assert [r["id"] for r in replies] == [1, 2]
    assert replies[1]["result"]["isError"] is False


def test_an_unknown_protocol_version_is_answered_with_the_servers_own():
    from k2mcp.server import PROTOCOL_VERSIONS, Server
    s = Server(out=None, session_factory=lambda: None)
    r = s.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                  "params": {"protocolVersion": "1999-01-01"}})
    assert r["result"]["protocolVersion"] == PROTOCOL_VERSIONS[0]
