import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def ctx(root):
    from windscope import io, pipeline, powercurve as pcm
    from windscope.ai.tools import ToolContext
    raw = io.load_csv(root / "data" / "sample_mast.csv")
    ref = io.load_csv(root / "data" / "sample_reference.csv")
    pc = pcm.load_curve(root / "data" / "power_curves" / "Generic_3.3MW_D140.csv", rotor_diameter=140)
    cfg = pipeline.AssessmentConfig(curve=pc, hub_height=140, n_turbines=10)
    prep = pipeline.prepare(raw)
    return ToolContext(raw, cfg, ref, prep, pipeline.run(raw, cfg, ref, prepared=prep))
