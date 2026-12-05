"""Use the reviewed Houdas splits with exactly the four application classes."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

from .data import HOUDAS, PUBLIC_PARTS, inspect, materialize, parse_labels, public_report, read_manifest
from .detector import NAMES

SOURCE = "roboflow-houdas-fruit-cokfu-v1"
SOURCE_URL = "https://universe.roboflow.com/houdas-workspace-mbdsg/fruit-cokfu/dataset/1"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def prepare(source, source_config, out):
    names = json.loads(source_config.read_text(encoding="utf-8-sig"))["names"]
    if len(names) != 10 or len(set(names)) != 10 or not set(NAMES.values()) <= set(names):
        raise ValueError("Expected the original ten Houdas classes with all four target classes")
    mapping = {names.index(name): index for index, name in NAMES.items()}
    manifests = (source / "manifest.jsonl", source / "test.jsonl")
    train_and_val, test = map(read_manifest, manifests)
    if {row["split"] for row in train_and_val} != {"train", "val"} or {row["split"] for row in test} != {"test"}:
        raise ValueError("Expected the reviewed Houdas validation and test split")
    rows = train_and_val + test
    for row in rows:
        if row.get("source") != SOURCE or row.get("provenance", {}).get("url") != SOURCE_URL:
            raise ValueError("Expected the reviewed Houdas Fruit v1 source in every row")
        label = Path(row["label"])
        original_boxes = parse_labels(label.read_text(encoding="utf-8-sig"), label, range(len(names)))
        if not original_boxes:
            raise ValueError(f"{label}: expected at least one annotated source object")
        row["boxes"] = [(mapping[index], *box) for index, *box in original_boxes if index in mapping]
        row["source"] = HOUDAS
        row["provenance"] = {**row["provenance"], "training_classes": list(NAMES.values())}

    report = public_report(rows, PUBLIC_PARTS)
    materialize(rows, out, separate_test=True)
    inspect(read_manifest(out / "manifest.jsonl") + read_manifest(out / "test.jsonl"), roboflow_only=True)
    audit = {
        "source": SOURCE_URL,
        "purpose": "public Roboflow experiment",
        "source_manifest_sha256": {file.name: digest(file) for file in manifests},
        "source_class_config_sha256": digest(source_config),
        "names": NAMES,
        "splits": report,
        "negative_definition": "Reviewed source image with no annotated target-class objects",
    }
    (out / "split-report.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Reviewed ten-class dataset directory")
    parser.add_argument("--source-config", type=Path, required=True, help="Ten-class training dataset.yaml")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.source_config, args.out)


if __name__ == "__main__":
    main()
