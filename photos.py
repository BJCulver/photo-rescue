"""Finding image files on disk.

Centralised because getting this wrong loses photos silently. An earlier
version globbed ``*.jpg`` in two places, which skipped ``.JPG``, ``.jpeg``
and ``.png`` -- extensions ``extract_email.py`` happily writes, since it
preserves whatever filename the MIME part carried. A photo could be
extracted, reported as kept, and then vanish from every later stage with no
warning.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

#: Extensions Pillow can open that a phone or mail client realistically sends.
SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUFFIXES


def iter_images(directory: Path) -> list[Path]:
    """Every image directly inside directory, in a stable, human order.

    Sorted by name length then name, so Pic9 precedes Pic10 without needing
    a full natural-sort. Subdirectories are skipped, which is what keeps
    ``originals/_excluded/`` out of the pipeline.

    The suffix is part of the key so that ``a.jpg``, ``a.jpeg`` and ``a.png``
    have a defined order rather than inheriting whatever ``iterdir`` returns.
    Downstream output names are derived from this order, and they must not
    change between machines.
    """
    return sorted(
        (p for p in directory.iterdir() if is_image(p)),
        key=lambda p: (len(p.stem), p.stem, p.suffix.lower()),
    )


def unique_path(directory: Path, name: str) -> Path:
    """A path under directory that does not already exist.

    Mail attachments are not required to have distinct filenames, and two
    different photos both called ``image.jpg`` is the common case in a
    forwarded thread. Writing both to the same path destroys one, so later
    collisions get ``-2``, ``-3`` and so on.
    """
    candidate = directory / name
    if not candidate.exists():
        return candidate
    stem, suffix = Path(name).stem, Path(name).suffix
    for n in range(2, 1000):
        candidate = directory / f"{stem}-{n}{suffix}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"cannot find a free filename for {name!r}")


def load_crops(path: Path) -> dict[str, list[int] | None]:
    """Read crops.json, rejecting anything that is not a filename map.

    This lives here, rather than in one consumer, because the validation
    was written once in upscale.py and the other two consumers kept a bare
    json.loads -- so a hand-edited file crashed detect_crops.py with a
    JSONDecodeError and crop_editor.py with an AttributeError. The file is
    documented as hand-editable, which makes it untrusted input in three
    places, not one.

    Values are checked too: each must be null or four integers. The bounds
    check against a specific image stays in upscale.validate_crop, which
    is the only caller that knows the image size.
    """
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise ValueError(f"{path}: not valid JSON ({err})") from err
    if not isinstance(data, dict):
        raise ValueError(
            f"{path}: expected an object mapping filenames to crops, "
            f"got {type(data).__name__}"
        )
    for name, value in data.items():
        if value is None:
            continue
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 4
            or not all(
                isinstance(v, int) and not isinstance(v, bool) for v in value
            )
        ):
            raise ValueError(
                f"{path}: {name}: crop must be null or 4 integers, got {value!r}"
            )
    return data


def same_directory(a: Path, b: Path) -> bool:
    """True if two paths name the same directory on disk.

    ``a.resolve() == b.resolve()`` is not sufficient. macOS ships a
    case-insensitive filesystem by default, so ``originals`` and
    ``ORIGINALS`` are one directory that resolves to two different strings
    -- which let ``-o ORIGINALS`` slip past an earlier version of this
    check and overwrite the source photos. os.path.samefile compares
    device and inode, which is what actually decides whether a write lands
    on the same files. Symlinks and bind mounts fall out correctly too.
    """
    try:
        return os.path.samefile(a, b)
    except OSError:
        # At least one path does not exist yet: fall back to a case-folded
        # textual compare, which is right for the common typo.
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(
            os.path.realpath(b)
        )
