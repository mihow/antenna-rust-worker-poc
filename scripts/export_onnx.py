"""
Export the three models of the anybug_mixed_v2_global_moths_2024 pipeline to ONNX.

Run once, by a maintainer, to produce the files the Rust worker downloads. The worker
itself never touches PyTorch. Inputs are the same checkpoints the AMI Data Companion
(ADC) downloads; see the weights_path of each class in trapdata/ml/models/.

    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
    pip install timm ultralytics onnx onnxruntime onnxslim
    python export_onnx.py --checkpoints /path/to/downloads --out ./models

The AnyBug checkpoint is unpickled by Ultralytics, so its SHA-256 is checked first,
as ADC does.
"""

import argparse
import hashlib
import json
import pathlib
import shutil

import timm
import torch

ANYBUG_SHA256 = "5e7926f081704dbdf19014bc4240e35e0bea1290c71f595fe4db39d1621db167"


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_classifier(arch: str, checkpoint: pathlib.Path, num_classes: int, size: int, out: pathlib.Path):
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("model_state_dict") or state
    model.load_state_dict(state)
    model.eval()
    dummy = torch.zeros(1, 3, size, size)
    torch.onnx.export(
        model,
        dummy,
        out,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def export_anybug(checkpoint: pathlib.Path, out: pathlib.Path):
    digest = sha256(checkpoint)
    if digest != ANYBUG_SHA256:
        raise SystemExit(f"SHA-256 of {checkpoint} is {digest}, expected {ANYBUG_SHA256}")
    from ultralytics import YOLO

    # dynamic=True keeps height and width free, so the worker can letterbox to the
    # smallest stride-32 rectangle, as Ultralytics' own predict() does for one image.
    exported = YOLO(str(checkpoint)).export(format="onnx", imgsz=1600, dynamic=True, simplify=True, opset=17)
    shutil.move(exported, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    src, out = args.checkpoints, args.out
    out.mkdir(parents=True, exist_ok=True)

    export_anybug(src / "Anybug-Mixed-v2-0.pt", out / "anybug_mixed_v2.onnx")

    orders = json.loads((src / "insect_order_category_map.json").read_text())
    export_classifier(
        "convnext_tiny_in22k",
        src / "convnext_tiny_in22k_worder0.5_wbinary0.5_run2_checkpoint.pt",
        len(orders),
        128,
        out / "insect_orders_2025.onnx",
    )

    species = json.loads((src / "global_category_map_with_names_20240828.json").read_text())
    export_classifier(
        "resnet50",
        src / "global_resnet50_20240828_b06d3b3a.pth",
        len(species),
        128,
        out / "global_moths_2024.onnx",
    )

    for name in sorted(out.glob("*.onnx")):
        print(f"{sha256(name)}  {name.name}  {name.stat().st_size} bytes")


if __name__ == "__main__":
    main()
