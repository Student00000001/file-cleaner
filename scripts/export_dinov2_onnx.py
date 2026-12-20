"""Export cached DINOv2-small PyTorch model to ONNX and verify numerical parity."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from file_cleaner.config import DEFAULT_DINOV2_MODEL, ONNX_DINOV2_FILENAME
from file_cleaner.paths import default_model_dir


def main() -> int:
    model_dir = default_model_dir()
    hf_cache = model_dir / ".hf_cache"
    hub_dir = hf_cache / "hub"
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    import timm
    import torch
    from timm.data import create_transform, resolve_model_data_config

    print(f"Loading PyTorch model {DEFAULT_DINOV2_MODEL} from {hub_dir} ...")
    model = timm.create_model(DEFAULT_DINOV2_MODEL, pretrained=True, num_classes=0)
    model.eval()
    data_cfg = resolve_model_data_config(model)
    print("Model data_config:", data_cfg)

    input_size = tuple(data_cfg["input_size"])  # (3, 518, 518)
    dummy = torch.randn(1, *input_size, dtype=torch.float32)

    out_path = model_dir / ONNX_DINOV2_FILENAME
    model_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".onnx.tmp")

    print(f"Exporting to {out_path} ...")
    # Use legacy TorchScript exporter (dynamo=False) for rock-solid self-contained single-file ONNX.
    torch.onnx.export(
        model,
        (dummy,),
        str(tmp_path),
        input_names=["pixel_values"],
        output_names=["embeddings"],
        dynamic_axes={"pixel_values": {0: "batch"}, "embeddings": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    tmp_path.replace(out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved {out_path} ({size_mb:.1f} MB)")

    # Verify numerical parity against PyTorch on 3 synthetic images (batch=3 dynamic axis check!).
    import onnxruntime as ort

    transform = create_transform(**data_cfg, is_training=False)
    rng = np.random.default_rng(0)
    batch_imgs = [
        Image.fromarray(rng.integers(0, 255, (640, 480, 3), dtype=np.uint8), mode="RGB")
        for _ in range(3)
    ]
    batch_t = torch.stack([transform(im) for im in batch_imgs], dim=0)
    with torch.inference_mode():
        pt_out = torch.nn.functional.normalize(model(batch_t), p=2, dim=1).numpy()

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    onnx_raw = sess.run(None, {"pixel_values": batch_t.numpy()})[0]
    onnx_out = onnx_raw / np.maximum(np.linalg.norm(onnx_raw, axis=1, keepdims=True), 1e-12)

    cos_sims = np.sum(pt_out * onnx_out, axis=1)
    min_cos = float(cos_sims.min())
    print(f"[OK] Parity check (batch=3) min cosine similarity: {min_cos:.8f}")
    if min_cos < 0.9999:
        print(f"ERROR: parity below 0.9999 ({min_cos})", file=sys.stderr)
        return 1

    # Save preprocessing stats JSON alongside ONNX? No — embed directly in embeddings.py constants!
    print("Exact preprocessing constants:")
    print(f"  input_size={input_size}, mean={data_cfg['mean']}, std={data_cfg['std']}, crop_pct={data_cfg.get('crop_pct')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
