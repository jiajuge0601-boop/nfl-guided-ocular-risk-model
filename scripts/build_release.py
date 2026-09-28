"""Create a source-only ZIP with an explicit file allowlist."""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path


FILES = (
    ".gitignore",
    "README.md",
    "DATA_SCHEMA.md",
    "config.example.json",
    "requirements.txt",
    "nfl_ors/__init__.py",
    "nfl_ors/model.py",
    "nfl_ors/losses.py",
    "nfl_ors/data.py",
    "nfl_ors/train.py",
    "scripts/prepare_teachers.R",
    "scripts/make_splits.R",
    "scripts/evaluate_survival.R",
    "scripts/build_release.py",
    "tests/test_model.py",
    "tests/test_training.py",
    "tests/test_cli.py",
    "tests/smoke_r_pipeline.R",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path to a new ZIP file")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        manifest = ["path,sha256,bytes"]
        for relative in FILES:
            path = root / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            content = path.read_bytes()
            archive.writestr(f"nfl_ors_transformer/{relative}", content)
            manifest.append(f"{relative},{hashlib.sha256(content).hexdigest()},{len(content)}")
        archive.writestr("nfl_ors_transformer/SOURCE_SHA256.csv", "\n".join(manifest) + "\n")
    print(f"SOURCE_RELEASE_OK {destination} files={len(FILES)}")


if __name__ == "__main__":
    main()
