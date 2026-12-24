# SPDX-License-Identifier: Apache-2.0
"""Export VoxGlueNet to ONNX (opset 17) / Apple CoreAI (.aimodel) + Singee model-manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch

from voxglue.config import VoxGlueConfig
from voxglue.model import build_voxglue_model

OUTPUT_NAMES = ["rider_db", "vocal_eq_db", "bgm_mid_cut_db", "global_params"]
WEIGHTS_LICENSE = "CC BY-NC-SA 4.0"
WEIGHTS_ATTRIBUTION = (
    "VoxGlue (Apache-2.0 code); weights trained on MUSDB18 / MedleyDB / MoisesDB "
    "(CC BY-NC-SA 4.0, non-commercial only)"
)


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def write_model_manifest(
    pack_dir: Path,
    cfg: VoxGlueConfig,
    artifact_path: Path,
    fmt: str,
) -> Path:
    digest, size_bytes = sha256_file(artifact_path)
    min_os = "27.0" if fmt in ("aimodel", "aimodelc") else "10.0"
    manifest: dict[str, Any] = {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "packs": [
            {
                "id": cfg.pack_id,
                "version": cfg.version,
                "format": fmt,
                "sha256": digest,
                "sizeBytes": max(1, size_bytes),
                "weightsLicense": WEIGHTS_LICENSE,
                "attribution": WEIGHTS_ATTRIBUTION,
                "minOsVersion": min_os,
                "nonCommercialOnly": True,
            }
        ],
    }
    manifest_path = pack_dir / "model-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def verify_onnx_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    dummy_input: torch.Tensor,
    atol: float = 1e-4,
) -> float | None:
    """Checks max abs output delta between PyTorch and ONNX Runtime if installed."""
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    with torch.no_grad():
        pt_outs = [t.cpu().numpy() for t in model(dummy_input)]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(OUTPUT_NAMES, {"features": dummy_input.cpu().numpy()})

    max_diff = 0.0
    for name, pt_arr, ort_arr in zip(OUTPUT_NAMES, pt_outs, ort_outs):
        diff = float(np.max(np.abs(pt_arr - ort_arr)))
        if diff > max_diff:
            max_diff = diff
        if diff > atol:
            raise RuntimeError(
                f"ONNX parity mismatch on output '{name}': max_abs_diff={diff:.6e} > atol={atol:.6e}"
            )
    return max_diff


def export_pack(
    model: torch.nn.Module,
    cfg: VoxGlueConfig,
    out_dir: str | Path,
    fmt: str = "onnx",
) -> Path:
    """Exports `model` + `voxglue_config.json` + `model-manifest.json` into `<out_dir>/<pack_id>/`."""
    pack_dir = Path(out_dir) / cfg.pack_id
    pack_dir.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    dummy = torch.zeros(1, cfg.audio.window_frames, cfg.audio.total_feat_dim, dtype=torch.float32)

    cfg.to_runtime_json(pack_dir / "voxglue_config.json")

    if fmt == "onnx":
        onnx_path = pack_dir / "model.onnx"
        export_kwargs: dict[str, Any] = {
            "export_params": True,
            "opset_version": 17,
            "do_constant_folding": True,
            "input_names": ["features"],
            "output_names": OUTPUT_NAMES,
        }
        # Ensure classic TorchScript exporter for broad opset 17 compatibility across PyTorch 2.x
        try:
            torch.onnx.export(model_cpu, dummy, str(onnx_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)

        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        max_diff = verify_onnx_parity(model_cpu, onnx_path, dummy, atol=1e-4)
        manifest_path = write_model_manifest(pack_dir, cfg, onnx_path, fmt="onnx")
        diff_msg = f"max_abs_diff={max_diff:.2e}" if max_diff is not None else "ort_not_installed"
        print(f"[voxglue.export] exported ONNX pack -> {pack_dir} ({diff_msg}, manifest={manifest_path})")
        return pack_dir

    if fmt == "aimodel":
        try:
            import coreai_torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Apple 27 CoreAI export requires `coreai-torch` (macOS 27 environment)."
            ) from exc
        aimodel_path = pack_dir / "model.aimodel"
        exported = torch.export.export(model_cpu, (dummy,))
        ai_model = coreai_torch.convert(exported, compute_precision="fp16")
        ai_model.save(str(aimodel_path))
        # Hash the primary artifact file inside the bundle (or single file)
        artifact_file = aimodel_path if aimodel_path.is_file() else next(aimodel_path.rglob("*"), aimodel_path)
        write_model_manifest(pack_dir, cfg, artifact_file, fmt="aimodel")
        print(f"[voxglue.export] exported CoreAI pack -> {pack_dir}")
        return pack_dir

    raise ValueError(f"Unsupported export format: {fmt!r} (expected 'onnx' or 'aimodel')")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VoxGlue checkpoint to ONNX / CoreAI pack")
    parser.add_argument("--config", type=str, default="configs/voxglue_v1.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to best.pt checkpoint")
    parser.add_argument("--init-random", action="store_true", help="Export randomly initialized weights (smoke test)")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--format", type=str, default="onnx", choices=["onnx", "aimodel"])
    args = parser.parse_args()

    cfg = VoxGlueConfig.from_yaml(args.config)
    model = build_voxglue_model(cfg)

    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
    elif not args.init_random:
        raise SystemExit("Pass either --checkpoint <path> or --init-random")

    export_pack(model, cfg, out_dir=args.out_dir, fmt=args.format)


if __name__ == "__main__":
    main()
