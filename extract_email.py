#!/usr/bin/env python3
"""Extract image attachments from a .eml file.

    python3 extract_email.py ~/Downloads/Photos.eml

Stdlib only -- this one runs without the venv.

Images land in originals/. Obvious non-photos (tiny avatars, mail-client
thumbnails) go to originals/_excluded/ rather than being deleted, so the
calls can be checked and reversed by hand. The source .eml is never modified.
"""

from __future__ import annotations

import argparse
import email
import email.policy
import hashlib
import struct
import sys
from collections.abc import Sequence
from pathlib import Path

import photos

#: (width, height) in pixels.
Size = tuple[int, int]
#: One manifest row: final filename, dimensions if readable, whether it was
#: set aside, and any note (rename, duplicate, or the exclusion reason).
Row = tuple[str, "Size | None", bool, "str | None"]

# A short edge below this is an icon or avatar, not a photo worth upscaling.
MIN_SHORT_EDGE = 150

# Only used for the manifest's "scale needed" column.
TARGET_H = 1080

# Formats a phone or mail client plausibly sends that Pillow will not open
# without an extra plugin. Named so the manifest can say what to do.
UNSUPPORTED_HINT = frozenset({".heic", ".heif", ".avif"})


def jpeg_dimensions(data: bytes) -> Size | None:
    """Read (width, height) from a JPEG's SOF marker, or None.

    Avoids a Pillow dependency so this script stays stdlib-only.
    """
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i < len(data) - 9:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2  # standalone markers carry no length field
            continue
        if marker == 0xDA:
            break  # start of scan; dimensions always precede it
        length = struct.unpack(">H", data[i + 2 : i + 4])[0]
        # SOF0..SOF15, excluding DHT (C4), JPG (C8) and DAC (CC).
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            h, w = struct.unpack(">HH", data[i + 5 : i + 9])
            return w, h
        i += 2 + length
    return None


def collect_images(eml_path: Path) -> list[tuple[str, bytes, Size | None]]:
    """Return [(filename, bytes, (w, h) or None)] for every image part."""
    with open(eml_path, "rb") as fh:
        msg = email.message_from_binary_file(fh, policy=email.policy.default)

    out = []
    for part in msg.walk():
        if part.get_content_maintype() != "image":
            continue
        # policy.default decodes RFC 2047 =?UTF-8?b?...?= filenames for us.
        name = part.get_filename()
        if not name:
            continue
        payload = part.get_payload(decode=True)
        if payload:
            out.append((Path(name).name, payload, jpeg_dimensions(payload)))
    return out


def is_excluded(name: str, dims: Size | None) -> str | None:
    """Reason this is not a photo the pipeline can use, or None.

    The suffix check matters as much as the size one. Every later stage
    finds files through photos.iter_images, so anything outside
    photos.SUFFIXES would be written here, counted as kept, and then be
    invisible from that point on -- HEIC being the obvious case, since it
    is what an iPhone produces by default. Setting it aside with a reason
    is the difference between "we told you" and silent loss.
    """
    if name.lower().startswith("thumbnail"):
        return "mail-client thumbnail"
    suffix = Path(name).suffix.lower()
    if suffix not in photos.SUFFIXES:
        hint = " -- convert to JPEG first" if suffix in UNSUPPORTED_HINT else ""
        return f"unsupported format {suffix or '(none)'}{hint}"
    if dims and min(dims) < MIN_SHORT_EDGE:
        return f"too small ({dims[0]}x{dims[1]})"
    return None


def extract(eml_path: Path, out_dir: Path) -> list[Row]:
    """Write every image to out_dir. Returns [(name, dims, note)]."""
    kept_dir, excl_dir = Path(out_dir), Path(out_dir) / "_excluded"
    kept_dir.mkdir(parents=True, exist_ok=True)
    excl_dir.mkdir(parents=True, exist_ok=True)

    # Index what is already on disk by content, so re-running does not
    # duplicate anything. Keying on content rather than filename is what
    # makes this idempotent even when two distinct photos share a name.
    on_disk: dict[str, Path] = {}
    for folder in (kept_dir, excl_dir):
        for existing in folder.iterdir():
            if existing.is_file():
                on_disk.setdefault(
                    hashlib.sha256(existing.read_bytes()).hexdigest(), existing
                )

    seen: dict[str, str] = {}
    rows: list[Row] = []
    for name, data, dims in collect_images(eml_path):
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            rows.append((name, dims, False, f"duplicate of {seen[digest]}"))
            continue
        seen[digest] = name

        reason = is_excluded(name, dims)
        if digest in on_disk:
            dest = on_disk[digest]
            rows.append((dest.name, dims, dest.parent == excl_dir, reason))
            continue

        # Distinct images may share a filename; never let one clobber another.
        dest = photos.unique_path(excl_dir if reason else kept_dir, name)
        dest.write_bytes(data)
        on_disk[digest] = dest
        note = reason
        if dest.name != name:
            note = f"{note}; " if note else ""
            note += f"renamed from {name} (filename already taken)"
        rows.append((dest.name, dims, bool(reason), note))
    return rows


def print_manifest(
    rows: Sequence[Row], eml_name: str, kept_dir: Path, excl_dir: Path
) -> None:
    """Worst-quality first, so the problem files are at the top."""
    print(f"\n{len(rows)} image parts in {eml_name}\n")
    print(f"{'file':<16} {'size':>10} {'MP':>6} {'x to 1080p':>11}  note")
    print("-" * 68)

    # Count on where the file actually landed. Counting on "has a note"
    # reported renamed and duplicate photos as discarded -- three distinct
    # photos sharing a filename were announced as "1 kept, 3 set aside"
    # while all three sat in originals/ and _excluded/ was empty.
    kept = excluded = 0
    for name, dims, was_excluded, note in sorted(
        rows, key=lambda r: (r[1][0] * r[1][1]) if r[1] else 0
    ):
        if dims and dims[1] > 0:
            w, h = dims
            size, mp, scale = f"{w}x{h}", f"{w * h / 1e6:.2f}", f"{TARGET_H / h:.1f}x"
        elif dims:
            # A SOF marker can declare zero height; untrusted bytes from an
            # email must not reach a divide.
            size, mp, scale = f"{dims[0]}x{dims[1]}", "?", "?"
        else:
            size = mp = scale = "?"
        print(f"{name:<16} {size:>10} {mp:>6} {scale:>11}  {note or ''}")
        if was_excluded:
            excluded += 1
        else:
            kept += 1

    print("-" * 68)
    print(f"{kept} photos -> {kept_dir}/")
    print(f"{excluded} set aside -> {excl_dir}/")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("eml", type=Path, help="path to the .eml file")
    ap.add_argument("-o", "--output", type=Path, default=Path("originals"))
    args = ap.parse_args(argv)

    if not args.eml.is_file():
        sys.exit(f"not a file: {args.eml}")

    rows = extract(args.eml, args.output)
    if not rows:
        sys.exit(f"no image attachments found in {args.eml}")

    print_manifest(rows, args.eml.name, args.output, args.output / "_excluded")
    print("\nNext: ./.venv/bin/python detect_crops.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
