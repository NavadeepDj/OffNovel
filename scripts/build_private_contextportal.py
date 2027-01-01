"""Build and install the novel app's private ContextPortal CLI."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
PATCH = Path(__file__).with_name("contextportal-private.patch")
BASE_TAG = "v0.7.0"
PRIVATE_VERSION = "0.7.0+novel.1"
PYTHON_VERSION = "3.13"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to a ContextPortal checkout with the release tag")
    args = parser.parse_args()
    source = args.source.resolve()

    DIST.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="contextportal-build-", dir=DIST) as temporary:
        staging = Path(temporary)
        archive = staging / "source.zip"
        subprocess.run(
            [
                "git", "-c", f"safe.directory={source.as_posix()}", "-C", str(source),
                "archive", "--format=zip", "--output", str(archive), BASE_TAG, "backend",
            ],
            check=True,
        )
        with ZipFile(archive) as source_archive:
            source_archive.extractall(staging)
        subprocess.run(
            ["git", "apply", f"--directory={staging.relative_to(ROOT).as_posix()}", str(PATCH)],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            [
                "uv", "build", "--python", PYTHON_VERSION, "--wheel", "--out-dir", str(DIST),
                str(staging / "backend"),
            ],
            check=True,
        )

    wheel = DIST / f"contextportal-{PRIVATE_VERSION}-py3-none-any.whl"
    venv = DIST / "contextportal-venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run(["uv", "venv", "--python", PYTHON_VERSION, str(venv)], check=True)
    subprocess.run(
        [
            "uv", "pip", "install", "--link-mode", "copy", "--reinstall-package", "contextportal",
            "--python", str(python), str(wheel),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
