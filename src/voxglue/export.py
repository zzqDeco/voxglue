# SPDX-License-Identifier: Apache-2.0
"""Export VoxGlueNet to ONNX (opset 17) / Apple CoreAI (.aimodel) + Singee model-manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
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
    "VoxGlue v5.0 (Apache-2.0 code); weights trained on MUSDB18-HQ / MedleyDB / MoisesDB "
    "(CC BY-NC-SA 4.0, non-commercial only)"
)
WEIGHTS_ATTRIBUTION_DFNET3 = (
    "VoxGlue v5.0 (Apache-2.0 code); weights trained on MUSDB18-HQ / MedleyDB / MoisesDB "
    "with DFNet3 vocal profile (CC BY-NC-SA 4.0, non-commercial only)"
)


class _FP16VoxGlueWrapper(torch.nn.Module):
    """Runs VoxGlue in FP16 internally for Apple Neural Engine / GPU while keeping external I/O FP32."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner.half()

    def forward(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rider_db, vocal_eq_db, bgm_mid_cut_db, global_params = self.inner(features.to(torch.float16))
        return (
            rider_db.to(torch.float32),
            vocal_eq_db.to(torch.float32),
            bgm_mid_cut_db.to(torch.float32),
            global_params.to(torch.float32),
        )


def canonical_sha256_and_size(path: Path) -> tuple[str, int]:
    """Matches `ModelPackManager.canonicalSHA256AndSize(at:)` in SingeeAssets."""
    digest = hashlib.sha256()
    if path.is_file():
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
        return digest.hexdigest(), size

    if not path.is_dir():
        raise FileNotFoundError(f"Expected file or directory at {path}")

    entries: list[tuple[str, Path]] = []
    for child in path.rglob("*"):
        if not child.is_file() or child.name == ".DS_Store":
            continue
        rel = child.relative_to(path).as_posix()
        entries.append((rel, child))
    entries.sort(key=lambda item: item[0].encode("utf-8"))

    total_size = 0
    for rel, child in entries:
        file_size = child.stat().st_size
        total_size += file_size
        digest.update(rel.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(f"{file_size}\n".encode("utf-8"))
        with child.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest(), total_size


def sha256_file(path: Path) -> tuple[str, int]:
    return canonical_sha256_and_size(path)


def write_model_manifest(
    pack_dir: Path,
    cfg: VoxGlueConfig,
    artifact_path: Path,
    fmt: str,
) -> Path:
    digest, size_bytes = canonical_sha256_and_size(artifact_path)
    min_os = "27.0" if fmt in ("aimodel", "aimodelc") else "10.0"
    attribution = (
        WEIGHTS_ATTRIBUTION_DFNET3
        if cfg.training.vocal_profile == "dfnet3"
        else WEIGHTS_ATTRIBUTION
    )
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
                "attribution": attribution,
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
            from coreai_torch import TorchConverter, get_decomp_table  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Apple 27 CoreAI export requires `coreai-torch` (macOS 27 environment)."
            ) from exc
        aimodel_path = pack_dir / "model.aimodel"
        wrapper = _FP16VoxGlueWrapper(model_cpu).eval()
        exported = torch.export.export(wrapper, (dummy,)).run_decompositions(get_decomp_table())
        converter = TorchConverter()
        converter.add_exported_program(
            exported,
            input_names=["features"],
            output_names=OUTPUT_NAMES,
            entrypoint_name="main",
        )
        program = converter.to_coreai()
        if aimodel_path.exists():
            if aimodel_path.is_dir():
                shutil.rmtree(aimodel_path)
            else:
                aimodel_path.unlink()
        program.save_asset(aimodel_path.resolve())
        manifest_path = write_model_manifest(pack_dir, cfg, aimodel_path, fmt="aimodel")
        print(f"[voxglue.export] exported CoreAI FP16 pack -> {pack_dir} (manifest={manifest_path})")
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
