"""Install ovnedo's inference dependencies beside the extension using Isaac Sim Python."""

import hashlib
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent / "exts/com.hcltech.rice.ovnedo"))
from com.hcltech.rice.ovnedo import BUNDLE, CHECKPOINT, REVISION, WEIGHTS_SHA256

TRITON = "3.6.0"


def check(folder):
    checkpoint = folder / CHECKPOINT
    if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise RuntimeError(f"Missing or mismatched NeDO checkpoint in {folder}")
    versions = {d.name: d.version for d in distributions(path=[str(folder)])}
    if versions.get("triton") != TRITON or not (folder / "triton/__init__.py").is_file():
        raise RuntimeError(f"Expected Triton {TRITON} in {folder}")


def install(folder):
    print("Installing the NeDO checkpoint and Triton…", flush=True)
    url = f"https://raw.githubusercontent.com/zhojyu/nedo/{REVISION}/checkpoints/{CHECKPOINT}"
    folder.mkdir()
    with urlopen(url, timeout=90) as response:
        weights = response.read()
    if hashlib.sha256(weights).hexdigest() != WEIGHTS_SHA256:
        raise RuntimeError("Unexpected NeDO checkpoint")
    (folder / CHECKPOINT).write_bytes(weights)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "--isolated",
            "install",
            "--target",
            str(folder),
            "--no-deps",
            "--no-cache-dir",
            "--disable-pip-version-check",
            "--only-binary=:all:",
            "--no-compile",
            f"triton=={TRITON}",
        ],
        check=True,
    )


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        raise SystemExit("Run this script with Isaac Sim 6.2's python.sh on Linux.")
    if BUNDLE.exists():
        check(BUNDLE)
    else:
        with TemporaryDirectory(dir=BUNDLE.parent) as tmp:
            target = Path(tmp) / "pip_prebundle"
            install(target)
            check(target)
            target.rename(BUNDLE)
    print(f"ovnedo is ready. Add {BUNDLE.parent.parent} to the extension search paths.")
