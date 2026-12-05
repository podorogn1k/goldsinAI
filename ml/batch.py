"""Run web-equivalent inference over a folder of JPEG and PNG images."""
import argparse
import json
from pathlib import Path

from .data import SUFFIXES
from .detector import Detector, load_rgb
from .evaluate import settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    if settings(args.weights, frozen["device"], frozen["threshold"]) != frozen:
        raise ValueError("Runtime differs from frozen settings")
    detector = Detector(args.weights, frozen["device"], frozen["threshold"])
    paths = sorted(path for path in args.images.rglob("*")
                   if path.is_file() and path.suffix.lower() in SUFFIXES)
    if not paths:
        raise ValueError(f"No images in {args.images}")
    results, errors = [], []
    for path in paths:
        name = path.relative_to(args.images).as_posix()
        try:
            results.append({"file": name, **detector.predict(load_rgb(path))})
        except Exception as error:
            errors.append({"file": name, "error": str(error)})
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump({"settings": frozen, "results": results, "errors": errors},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
    if errors:
        raise SystemExit(f"{len(errors)} files failed; see {args.out}")


if __name__ == "__main__":
    main()
