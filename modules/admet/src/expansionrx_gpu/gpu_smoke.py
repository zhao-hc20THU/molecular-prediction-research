"""One-device CUDA smoke for the reviewed server environment.

This module is not a campaign stage and never reads project data.  An operator
invokes it explicitly once per statically assigned GPU.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Sequence

import numpy as np


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    encoded = (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"GPU smoke output is write-once: {path}")
    with NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_smoke(*, physical_gpu: int, output: Path) -> dict[str, object]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible != str(physical_gpu):
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES must be exactly {physical_gpu}, observed {visible!r}"
        )
    affinity = sorted(os.sched_getaffinity(0))
    if not 1 <= len(affinity) <= 2:
        raise RuntimeError(f"GPU smoke must be pinned to at most two CPU cores: {affinity}")

    import torch
    import xgboost

    if torch.__version__.split("+", 1)[0] != "2.7.1" or torch.version.cuda != "12.8":
        raise RuntimeError("Torch 2.7.1 CUDA 12.8 is required")
    if xgboost.__version__ != "3.2.0":
        raise RuntimeError("XGBoost 3.2.0 is required")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The statically visible CUDA device is unavailable or ambiguous")

    rng = np.random.default_rng(20_260_730 + physical_gpu)
    features = rng.normal(size=(256, 24)).astype(np.float32)
    target = (
        0.7 * features[:, 0]
        - 0.3 * features[:, 1]
        + rng.normal(scale=0.05, size=len(features))
    ).astype(np.float32)
    estimator = xgboost.XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        device="cuda",
        n_estimators=16,
        max_depth=3,
        learning_rate=0.1,
        n_jobs=2,
        random_state=20_260_730 + physical_gpu,
    )
    estimator.fit(features, target)
    prediction = np.asarray(estimator.predict(features), dtype=np.float32)
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise RuntimeError("XGBoost CUDA smoke prediction is invalid")
    booster_config = estimator.get_booster().save_config()
    if '"device":"cuda:0"' not in booster_config.replace(" ", ""):
        raise RuntimeError("XGBoost did not retain the CUDA device configuration")

    tensor = torch.from_numpy(features[:64]).to("cuda")
    gram = tensor @ tensor.T
    checksum = sha256(gram.detach().cpu().numpy().tobytes()).hexdigest()
    result: dict[str, object] = {
        "schema": "expansionrx_gpu.gpu_smoke.v1",
        "physical_gpu": physical_gpu,
        "visible_cuda_devices": visible,
        "torch_visible_device": 0,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "xgboost_version": xgboost.__version__,
        "cpu_affinity": affinity,
        "cpu_affinity_count": len(affinity),
        "xgboost_prediction_sha256": sha256(prediction.tobytes()).hexdigest(),
        "torch_gram_sha256": checksum,
        "status": "success",
    }
    _atomic_json(output, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m expansionrx_gpu.gpu_smoke")
    parser.add_argument("--physical-gpu", type=int, choices=range(4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            run_smoke(physical_gpu=args.physical_gpu, output=args.output),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
