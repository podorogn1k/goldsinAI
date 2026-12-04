"""Explicit reproducible Ultralytics training or fine-tuning."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

from .data import check_limits, inspect, public_report, read_manifest
from .detector import IMAGE_SIZE, NAMES, load_model
from .evaluate import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--own-only", action="store_true")
    mode.add_argument("--roboflow-only", action="store_true")
    parser.add_argument("--code-version", help="Commit identifier for a copy without Git metadata")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.imgsz) < 1 or args.workers < 0:
        parser.error("epochs, batch and imgsz must be positive; workers must be nonnegative")
    rows = read_manifest(args.manifest)
    inspect(rows, roboflow_only=args.roboflow_only)
    report = public_report(rows, ("train", "val")) if args.roboflow_only else check_limits(rows)
    if any(row["split"] == "organizer" for row in rows):
        raise ValueError("Keep organizer data separate")
    root = args.manifest.resolve().parent
    for row in rows:
        image = Path(row["image"]).relative_to(root)
        expected = root / "labels" / Path(*image.parts[1:]).with_suffix(".txt")
        if image.parts[0] != "images" or expected != Path(row["label"]):
            raise ValueError("Use the dataset produced by ml.data merge")
    if args.own_only:
        rows = [row for row in rows if row["source"] == "own"]
    code_version = args.code_version or subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True
    ).strip()
    model = load_model(args.weights)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val"):
        (output / f"{split}.txt").write_text(
            "".join(Path(row["image"]).as_posix() + "\n" for row in rows if row["split"] == split),
            encoding="utf-8",
        )
    # JSON is a YAML 1.2 subset. Absolute lists also work when launched outside the checkout.
    dataset = output / "dataset.yaml"
    dataset.write_text(json.dumps({"path": output.as_posix(), "train": "train.txt",
                                   "val": "val.txt", "names": list(NAMES.values())}, indent=2),
                       encoding="utf-8")
    config = dict(data=str(dataset), project=str(output), name="fit", exist_ok=False,
                  seed=args.seed, device=args.device, epochs=args.epochs, batch=args.batch,
                  imgsz=args.imgsz, workers=args.workers, deterministic=True, amp=False,
                  optimizer="AdamW", lr0=0.001)
    metadata = dict(
        config=config, code_version=code_version, own_only=args.own_only, roboflow_only=args.roboflow_only,
        initial_weights_sha256=digest(args.weights), manifest_sha256=digest(args.manifest),
        dataset_sample_sha256=[{"image": digest(row["image"]), "label": digest(row["label"])}
                               for row in rows],
        python=platform.python_version(), system=platform.platform(),
        versions={name: version(name) for name in ("ultralytics", "torch", "torchvision", "Pillow")},
    )
    for name, value in (("run.json", metadata), ("validation.json", report)):
        (output / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    model.train(**config)
    print(f"Application checkpoint: {output / 'fit' / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
