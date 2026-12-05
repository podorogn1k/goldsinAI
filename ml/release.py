"""Download the model artifacts pinned by this branch."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "configs" / "ml" / "release.json"
RELEASES = "https://github.com/podorogn1k/goldsinAI/releases/download"


def verify(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{path.name}: SHA-256 does not match the branch pin")


def download(pin, parent):
    tag = pin["tag"]
    files = pin["sha256"]
    destination = parent / tag
    if destination.exists():
        for name, digest in files.items():
            verify(destination / name, digest)
        return destination
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / tag
        stage.mkdir()
        for name, digest in files.items():
            print(f"Downloading {name} from {tag}", flush=True)
            with urlopen(f"{RELEASES}/{tag}/{name}", timeout=60) as response:
                with (stage / name).open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            verify(stage / name, digest)
        stage.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".model-artifacts",
                        help="Parent directory for the release-tagged folder")
    args = parser.parse_args()
    if not PIN.is_file():
        parser.exit(1, "The model release has not been pinned on this branch yet.\n")
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    try:
        result = download(pin, args.out.resolve())
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not prepare release {pin['tag']}: {error}\n")
    print(result)


if __name__ == "__main__":
    main()
