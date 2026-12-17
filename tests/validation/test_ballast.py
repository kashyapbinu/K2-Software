"""
Ballast added to a design tree is counted (core.components.add_ballast).

Only body tubes and stages hold children in K2, and the AI assistant put
nose ballast inside the NoseCone, where no mass sum ever saw it: on
rocket.ork, 0.1 kg left the CG at 0.907 m before and after.
"""
import pytest

from core.components import BodyTube, NoseCone, RocketAssembly, add_ballast
from validation.cases.rocket_canonical import canonical_assembly


def test_nose_ballast_is_counted_in_the_mass_and_moves_the_cg_forward():
    asm = canonical_assembly()
    m0, cg0 = asm.total_mass(), asm.compute_cg()
    mc = add_ballast(asm, 0.5, "nose")
    assert asm.total_mass() == pytest.approx(m0 + 0.5)
    assert asm.compute_cg() < cg0
    # In the forward-most body tube, at the nose cone's base, not in the nose.
    assert isinstance(mc.parent, BodyTube) and not isinstance(mc.parent, NoseCone)
    nose = next(c for c in asm.all_components() if isinstance(c, NoseCone))
    assert mc.position == pytest.approx(nose.position + nose.length)


def test_tail_ballast_sits_at_the_aft_end_and_moves_the_cg_aft():
    asm = canonical_assembly()
    cg0 = asm.compute_cg()
    mc = add_ballast(asm, 0.5, "tail")
    assert asm.compute_cg() > cg0
    tube = mc.parent
    assert mc.position + mc.component_length() == pytest.approx(
        tube.position + tube.component_length())


def test_ballast_refuses_a_design_without_a_body_tube_or_a_bad_mass():
    with pytest.raises(ValueError):
        add_ballast(RocketAssembly(), 0.1)
    with pytest.raises(ValueError):
        add_ballast(canonical_assembly(), 0.0)
