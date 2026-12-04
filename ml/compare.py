"""Compare YOLO11n and YOLO11s reports on the same validation samples."""
import argparse
import json
from pathlib import Path

from .evaluate import digest

MODELS = ("yolo11n", "yolo11s")
METRICS = ("map50", "map50_95", "by_class", "macro_f1", "count_mae", "speed")


def compare(reports):
    baseline, candidate = (reports[name] for name in MODELS)
    if any(report["split"] != "val" or not report.get("validation_samples")
           for report in reports.values()):
        raise ValueError("Both inputs must be own validation or Roboflow validation reports")
    source = baseline.get("validation_source", "own")
    if source != candidate.get("validation_source", "own"):
        raise ValueError("Validation sources differ")
    if baseline["validation_samples"] != candidate["validation_samples"]:
        raise ValueError("Validation samples differ")
    if {key: value for key, value in baseline["settings"].items()
        if key not in {"threshold", "weights_sha256"}} != {
            key: value for key, value in candidate["settings"].items()
            if key not in {"threshold", "weights_sha256"}}:
        raise ValueError("Inference settings or dependencies differ")
    if baseline["settings"]["weights_sha256"] == candidate["settings"]["weights_sha256"]:
        raise ValueError("Expected distinct checkpoints")
    # max preserves the lighter baseline on a complete tie.
    winner = max(MODELS, key=lambda name: (reports[name]["macro_f1"],
                 reports[name]["map50_95"], -reports[name]["count_mae"]["total"]))
    return {"selected_model": winner, "settings": reports[winner]["settings"],
            "validation_source": source,
            "models": {name: {**{key: report[key] for key in METRICS},
                              "threshold": report["settings"]["threshold"],
                              "weights_sha256": report["settings"]["weights_sha256"]}
                       for name, report in reports.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for model in MODELS:
        parser.add_argument(f"--{model}", type=Path, required=True, help="Validation report")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {model: getattr(args, model) for model in MODELS}
    result = compare({name: json.loads(path.read_text(encoding="utf-8"))
                      for name, path in paths.items()})
    result["validation_report_sha256"] = {name: digest(path) for name, path in paths.items()}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(result["selected_model"])


if __name__ == "__main__":
    main()
