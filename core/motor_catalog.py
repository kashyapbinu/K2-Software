"""
The motor catalogue (``data/motors.json``, ThrustCurve.org data) and the one
way a catalogue entry becomes RocketState fields.

The Propulsion tab and the headless MCP server (``k2mcp``) both install a
catalogue motor through :func:`motor_state_fields`, so a motor picked by
either flies the same masses and thrust.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger("K2.MotorCatalog")

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "motors.json"


def load_catalog(path: Path = CATALOG_PATH) -> list:
    """Every catalogue entry, or [] when the file is missing or unreadable."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        logger.warning("Motor catalogue not loaded (%s): %s", path, exc)
        return []


def sanitized_masses(m: dict) -> tuple:
    """(propellant_mass, dry_mass) with catalog-data repair.

    ThrustCurve hybrids (Contrail, SkyRipper, RATT…) list only the fuel
    grain as propellant_mass — the oxidizer is missing, so the implied
    Isp is absurd (500–16000 s) and the sim would deplete almost no mass
    while delivering the full impulse. Reconstruct an effective expended
    mass from the impulse at a typical delivered Isp instead. Also guards
    corrupt entries where propellant_mass exceeds total_mass.
    """
    imp = m.get("total_impulse", 0.0)
    prop = m.get("propellant_mass", 0.0)
    total = m.get("total_mass", 0.0)
    isp = imp / (prop * 9.81) if prop > 0 else 0.0
    if prop <= 0 or isp > 350.0 or (total > 0 and prop >= total):
        prop_fixed = imp / (9.81 * 200.0)   # typical delivered Isp ≈ 200 s
        if total > 0:
            prop_fixed = min(prop_fixed, 0.9 * total)
        logger.warning(
            f"Motor {m.get('designation')}: implausible catalog masses "
            f"(prop={prop*1000:.1f} g, Isp={isp:.0f} s) — using effective "
            f"expended mass {prop_fixed*1000:.1f} g (hybrid oxidizer not in catalog)")
        prop = prop_fixed
    dry = max(0.0, total - prop)
    return prop, dry


def motor_state_fields(m: dict) -> dict:
    """RocketState fields for catalogue entry *m*, before its measured
    thrust curve is known: the custom curve is cleared, because the sim
    prefers it over the trapezoid and a stale one would fly the previous
    motor under this one's name. The caller then applies the measured curve
    when one is available (``data.thrust_curves``)."""
    prop, dry = sanitized_masses(m)
    return dict(
        motor_designation=m["designation"], motor_avg_thrust=m["avg_thrust"],
        # 0 = the catalogue gives no peak. It was stored as 1.4 x the
        # average, which then read as a rated value in the report and
        # the structural load cases. The thrust curve still assumes
        # that peak (staging.trapezoid_thrust_curve), and says so.
        motor_max_thrust=m.get("max_thrust", 0.0),
        motor_total_impulse=m["total_impulse"], motor_burn_time=m["burn_time"],
        propellant_mass=prop, propellant_mass_initial=prop,
        motor_dry_mass=dry,
        motor_length=m.get("length", 0.0),
        custom_thrust_curve=[])


def search_motors(catalog: list, impulse_class=None, min_impulse_Ns=None,
                  max_impulse_Ns=None, max_diameter_mm=None, min_avg_thrust_N=None,
                  manufacturer=None, limit=10) -> dict:
    """Catalogue entries matching every filter given, lowest impulse first:
    ``{"matches": n, "motors": [up to *limit* (max 30) rows]}``. Used by the
    AI assistant and the MCP server."""
    out = []
    for m in catalog:
        if impulse_class and m.get("class", "").upper() != str(impulse_class).upper():
            continue
        imp = m.get("total_impulse", 0.0)
        if min_impulse_Ns is not None and imp < float(min_impulse_Ns):
            continue
        if max_impulse_Ns is not None and imp > float(max_impulse_Ns):
            continue
        if max_diameter_mm is not None and m.get("diameter", 0) * 1000 > float(max_diameter_mm) + 1e-6:
            continue
        if min_avg_thrust_N is not None and m.get("avg_thrust", 0) < float(min_avg_thrust_N):
            continue
        if manufacturer and str(manufacturer).lower() not in str(m.get("manufacturer", "")).lower():
            continue
        out.append({
            "designation": m.get("designation"), "manufacturer": m.get("manufacturer"),
            "class": m.get("class"), "diameter_mm": round(m.get("diameter", 0) * 1000),
            "length_mm": round(m.get("length", 0) * 1000) if m.get("length") else None,
            "total_impulse_Ns": round(imp, 1), "avg_thrust_N": round(m.get("avg_thrust", 0), 1),
            "burn_time_s": round(m.get("burn_time", 0), 2),
            "total_mass_kg": round(m.get("total_mass", 0), 3),
            "availability": m.get("availability")})
    out.sort(key=lambda r: r["total_impulse_Ns"])
    return {"matches": len(out), "motors": out[: max(1, min(int(limit or 10), 30))]}


def find_motor(catalog: list, designation: str):
    """The entry whose designation is *designation* (case-insensitive), else
    the first that contains it, else None."""
    want = str(designation).strip().upper()
    if not want:
        return None
    exact = next((x for x in catalog
                  if str(x.get("designation", "")).upper() == want), None)
    if exact is not None:
        return exact
    return next((x for x in catalog
                 if want in str(x.get("designation", "")).upper()), None)
