#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 - <<'PY'
import json,numpy as np
from pathlib import Path
rng=np.random.default_rng(42)
inputs=json.loads(Path("src/examples/mlp.json").read_text())["inputs"]
np.savez("build/inputs.npz",**{x:rng.standard_normal(shape,dtype=np.float32)*0.1 for x,shape in inputs.items()})
PY
python3 src/python/morpharc.py src/examples/mlp.json --inputs build/inputs.npz --save build/reference_run.npy "$@" | tee build/latest.txt
python3 src/python/deploy.py "$(head -1 build/latest.txt)" build/inputs.npz build/deployed.npy
python3 - <<'PY'
import numpy as np
np.testing.assert_allclose(np.load("build/reference_run.npy"),np.load("build/deployed.npy"),rtol=1e-4,atol=1e-5)
print("Deployment verified")
PY
