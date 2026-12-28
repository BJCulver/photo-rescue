"""Finding image files on disk.

Centralised because getting this wrong loses photos silently. An earlier
version globbed ``*.jpg`` in two places, which skipped ``.JPG``, ``.jpeg``
and ``.png`` -- extensions ``extract_email.py`` happily writes, since it
preserves whatever filename the MIME part carried. A photo could be
extracted, reported as kept, and then vanish from every later stage with no
warning.
"""

from __future__ import annotations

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
