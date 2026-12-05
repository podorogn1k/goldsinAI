"""Prepare a public training subset from the official Roboflow ZIP."""
import argparse
from pathlib import Path
import tempfile

from .data import write_manifest
from .roboflow import VERSION, import_fruits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["roboflow-fruits"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True, help="Official local Roboflow ZIP")
    parser.add_argument("--version", type=int, choices=[VERSION], required=True,
                        help="Version of Fruit Detection and Classification")
    parser.add_argument("--approved", type=Path, help="Reviewed Roboflow member list and archive SHA-256")
    parser.add_argument("--all-splits", action="store_true",
                        help="Review archive splits together for new grouped train/val/test partitions")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists():
        parser.error("--out must be new")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        (stage / "images").mkdir(parents=True)
        (stage / "labels").mkdir()
        records = []
        import_fruits(stage, records, args.archive, args.version, args.approved, all_splits=args.all_splits)
        if args.approved is None:
            print("Review audit.json, images and labels before generating a train manifest")
        else:
            write_manifest(stage / "manifest.jsonl", records)
        stage.rename(output)
    if records:
        print(f"{args.source}: {len(records)} images")


if __name__ == "__main__":
    main()
