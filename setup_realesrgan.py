#!/usr/bin/env python3
"""Download and install the Real-ESRGAN upscaler into tools/.

    python3 setup_realesrgan.py

Fetches the upstream macOS release, verifies its SHA-256, unpacks the binary
and models into tools/, marks the binary executable and clears the macOS
quarantine flag so Gatekeeper will run it. Stdlib only, and safe to re-run --
it exits early if the binary is already in place.

The release is a universal binary, so it runs natively on Apple Silicon.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path

URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip"
)
SHA256 = "e0ad05580abfeb25f8d8fb55aaf7bedf552c375b5b4d9bd3c8d59764d2cc333a"
BINARY = "realesrgan-ncnn-vulkan"

# The release ships demo media we have no use for.
JUNK = {"input.jpg", "input2.jpg", "onepiece_demo.mp4"}


def download(url: str, dest: Path, quiet: bool = False) -> None:
    with urllib.request.urlopen(url) as r, open(dest, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 16):
            fh.write(chunk)
            done += len(chunk)
            if not quiet and total:
                pct = 100 * done / total
                print(f"\r  {pct:5.1f}%  {done >> 20} / {total >> 20} MiB",
                      end="", flush=True)
    if not quiet:
        print()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def models_present(tools: Path) -> bool:
    return any((tools / "models").glob("*.param"))


def install(tools: Path, quiet: bool = False) -> Path:
    target = tools / BINARY
    # Check the models too: a run interrupted mid-unzip leaves the binary
    # behind, and "already installed" would then hide a broken install
    # until Real-ESRGAN failed opaquely much later.
    if target.is_file() and models_present(tools):
        if not quiet:
            print(f"already installed: {target}")
        return target

    tools.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        zip_path = Path(td) / "realesrgan.zip"
        if not quiet:
            print(f"downloading {URL}")
        download(URL, zip_path, quiet)

        digest = sha256(zip_path)
        if digest != SHA256:
            raise SystemExit(
                f"checksum mismatch\n  expected {SHA256}\n  got      {digest}\n"
                "Refusing to install. The release may have been re-cut upstream."
            )
        if not quiet:
            print("checksum ok")

        with zipfile.ZipFile(zip_path) as z:
            for member in z.namelist():
                name = Path(member).name
                if not name or name in JUNK or member.endswith("/"):
                    continue
                if ".." in Path(member).parts or Path(member).is_absolute():
                    continue  # never let an archive escape tools/
                rel = Path("models") / name if "models/" in member else Path(name)
                out = tools / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)

    target.chmod(0o755)
    if sys.platform == "darwin":
        # Without this macOS refuses to launch the unsigned binary. xattr
        # does not exist elsewhere, and subprocess.run raises rather than
        # returning non-zero, so this must stay guarded.
        subprocess.run(
            ["xattr", "-dr", "com.apple.quarantine", str(target)],
            capture_output=True,
        )
    if not quiet:
        print(f"installed {target}")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-t", "--tools", type=Path, default=Path("tools"))
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args(argv)

    if sys.platform != "darwin":
        print("warning: this release is macOS-only", file=sys.stderr)

    target = install(args.tools, args.quiet)
    models = sorted(p.name for p in (args.tools / "models").glob("*.param"))
    print(f"{len(models)} models available")
    print("\nNow run:  ./.venv/bin/python upscale.py --engine realesrgan")
    return 0 if target.is_file() else 1


if __name__ == "__main__":
    sys.exit(main())
