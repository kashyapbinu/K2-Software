# K2 Aerospace — Rocket Simulation Platform

Integrated aerospace digital twin for high-power and experimental rockets: 6DOF
flight simulation, aerodynamics, propulsion / internal ballistics, structures,
recovery, CFD and FEM tooling, with a PyQt6 desktop UI.

**Current release: v1.1.0.** Download the Windows installer (`K2-Setup.exe`)
from the [latest release](https://github.com/kashyapbinu/K2-Software/releases/latest);
installed copies update themselves through the in-app updater.

## Modules

| Package | Purpose |
|---|---|
| `physics/` | Aerodynamics (Barrowman port), propulsion, internal ballistics, structures, drag tables |
| `core/` | Simulation engine (6DOF), integrators (RK4 / RK45 Dormand-Prince), Monte Carlo, optimization, DOE |
| `environment/` | ISA atmosphere, wind, turbulence, weather profiles |
| `dynamics/` | Flutter (NACA TN-4197 + p-k), aeroelastic, vibration |
| `recovery/` | Drogue / main chute, descent dynamics, deployment logic |
| `avionics/` | Flight computer, sensors, Kalman state estimation, telemetry |
| `cfd/` | SU2 / meshing interface, boundary layer, shock detection, sweeps |
| `structures/` | FEM interface (CalculiX), thermal, pressure mapping, reporting |
| `vehicle/` | Component model, builder, mass/inertia |
| `ui/` | PyQt6 workspaces (design, sim, aero, propulsion, structures, dynamics, Monte Carlo, results) |
| `visualization/` | 3D viewer, mission visualizer |

## Requirements

```
PyQt6>=6.5
pyvista>=0.43
pyvistaqt>=0.11
numpy>=1.24
scipy>=1.10
scikit-learn>=1.3
```

## Run

```bash
pip install -r requirements.txt
python main.py
```

## Use K2 from Claude (MCP server)

K2 can be driven by Claude Code, Claude Desktop or any other MCP client: open
a project or an OpenRocket file, pick a motor, add ballast, fly it, run Monte
Carlo, solve ballast or airbrake area for a target apogee, check rules and
write the technical report, with no window open. With the app installed:

```
claude mcp add k2 -- "C:\Program Files\K2 AeroSim\K2.exe" --mcp
```

From source: `python -m k2mcp`. Tools and setup: [`k2mcp/README.md`](k2mcp/README.md).

## Notes

- Physics verified against ISA tables, OpenRocket Barrowman method, NACA TN-4197
  flutter, and Roark thin-shell stress formulas.
- Large run artifacts (`cfd_run/`, `fem_run/`), bundled SU2 binaries (`bin/`),
  and the vendored upstream `scratch/openMotor_repo/` are excluded from version
  control — see `.gitignore`.

## License

Licensed under the **GNU General Public License v3.0** — see [`LICENSE`](LICENSE).

The aerodynamics and drag-table modules (`physics/aerodynamics.py`,
`physics/drag_tables.py`) are ported from [OpenRocket](https://openrocket.info)
(GPL-3.0, © Sampo Niskanen and contributors); this project is therefore a
derivative work and is distributed under the same GPL-3.0 terms.
