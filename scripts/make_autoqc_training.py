"""Build data/autoqc_training.npz: labelled readings from 240 made-up masts with planted faults (about 1 minute).

Run again after changing simulate.py or features.py:  python scripts/make_autoqc_training.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windscope.autoqc import model  # noqa: E402

if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(model.simulated_examples, range(240)))
    out = {}
    for kind in model.FEATURES:
        got = [p[kind] for p in parts if kind in p]
        out[f"{kind}_X"] = np.concatenate([g[0] for g in got]).astype("float16")
        out[f"{kind}_y"] = np.concatenate([g[1] for g in got])
    np.savez_compressed(model.TRAINING, **out)
    print({k: v.shape for k, v in out.items()}, model.TRAINING.stat().st_size // 1024, "KB")
