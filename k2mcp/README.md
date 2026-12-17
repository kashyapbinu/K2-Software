# K2 AeroSim MCP server

Lets an MCP client (Claude Code, Claude Desktop, or any other) open a K2
project, change it, fly it and write the report, with no window open. Every
tool calls the code the app uses: the Simulation tab's 6DOF engine, the Monte
Carlo engine, the apogee tools, the rules checker and the technical report.

No extra packages: the protocol (JSON-RPC 2.0 over stdio) is implemented in
`k2mcp/server.py`. Needs the app's own Python environment (`requirements.txt`).

## Run

From the repository root:

```
python -m k2mcp
```

It waits for a client on stdin/stdout. Logs go to stderr.

## Connect

**Installed app** (no source checkout or Python needed): the installer's
`K2.exe` serves the same tools with `--mcp`.

```
claude mcp add k2 -- "C:\Program Files\K2 AeroSim\K2.exe" --mcp
```

**Claude Code**, this repository: `.mcp.json` at the root already registers it
as `k2`. Elsewhere, from source:

```
claude mcp add k2 -e QT_API=pyqt6 -- python "C:\path\to\K2 Software\k2mcp\__main__.py"
```

**Claude Desktop**: `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "k2": {
      "command": "python",
      "args": ["C:\\path\\to\\K2 Software\\k2mcp\\__main__.py"],
      "env": {"QT_API": "pyqt6"}
    }
  }
}
```

Use the full path to the Python that runs the app if `python` on PATH is a
different one.

## Tools

| Tool | What it does |
|---|---|
| `open_project` | Open a `.k2` / `.k2proj` / `.json` project or import an `.ork` |
| `load_example_rocket` | The canonical validation rocket (4 in, L1090W) |
| `save_project` | Save as `.k2` (state and design tree) |
| `get_design` | Geometry, liftoff mass, CG / CP / margin, Cd0, motor, launch, recovery |
| `list_components` | The design tree with positions and dimensions |
| `set_parameter` | One design or launch parameter (the AI assistant's list) |
| `add_ballast` | Ballast at the nose cone's base or the tail |
| `search_motors`, `select_motor` | The ThrustCurve catalogue; cached measured curves only (no network) |
| `run_flight` | 6DOF flight to landing on the Simulation tab's engine |
| `get_flight_result`, `get_flight_series` | The last flight's summary and downsampled time series |
| `run_monte_carlo`, `export_landing_map` | Dispersion statistics, landing ellipse, KML / CSV |
| `solve_ballast`, `solve_airbrake`, `apogee_sensitivity` | Target-apogee tools (batch engine) |
| `list_rule_sets`, `check_rules` | Rules against the last flight or every Monte Carlo flight |
| `get_readiness` | The Readiness board: what is current, stale or not run |
| `write_report` | The technical report PDF |

Units are SI on every tool, as on `RocketState`.

## Limits

- One rocket per server process; requests are handled in order, so a long
  Monte Carlo run holds up the next call.
- CFD (SU2), structures (CalculiX) and flutter are not exposed; they run in
  the app.
- Design-tree rockets: fin and nose parameters and ballast can be edited;
  other component edits are made in the Design tab.
- Staged rockets fly in `run_flight`; Monte Carlo and the apogee tools refuse
  them (as in the app), and `select_motor` is single-stage only.
- The installed `K2.exe` does not serve MCP yet; run it from source.
