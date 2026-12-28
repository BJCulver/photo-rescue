#!/usr/bin/env python3
"""Crop, upscale and frame photos for a slideshow.

    ./.venv/bin/python upscale.py                      # auto engine, 1920x1080
    ./.venv/bin/python upscale.py --engine realesrgan
    ./.venv/bin/python upscale.py --dry-run

Aspect ratio is preserved by construction: one scale factor is applied to
both axes, never an independent width and height. Nothing is ever stretched.
The only pixels discarded are the crops approved in crops.json.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

import photos
import review

#: (width, height) in pixels.
Size = tuple[int, int]
#: (x0, y0, x1, y1), right/bottom exclusive, as Pillow's crop wants.
Rect = tuple[int, int, int, int]

# Applied after upscaling. threshold=3 is the part that matters: it leaves
# flat areas alone, so the JPEG blocking these files carry in skies and walls
# is not amplified into visible noise.
UNSHARP = {"radius": 1.5, "percent": 70, "threshold": 3}

REALESRGAN_MODEL = "realesrgan-x4plus"
REALESRGAN_NATIVE = 4  # the model's native scale factor
ESRGAN_TIMEOUT = 300   # seconds per image; it takes ~7s on an M1
BINARY_NAME = "realesrgan-ncnn-vulkan"


# --------------------------------------------------------------------------
# planning


def plan_resize(
    w: int, h: int, canvas: Size, max_scale: float | None = None
) -> tuple[int, int, float, bool]:
    """Fit w*h inside canvas, preserving aspect ratio.

    Returns (target_w, target_h, scale, clamped). A single scale factor is
    applied to both axes -- this is what guarantees no stretching.
    """
    cw, ch = canvas
    scale = min(cw / w, ch / h)
    clamped = max_scale is not None and scale > max_scale
    if clamped:
        scale = max_scale
    return max(1, round(w * scale)), max(1, round(h * scale)), scale, clamped


def aspect_drift(src_w: int, src_h: int, out_w: int, out_h: int) -> float:
    """How far an output strays from the source ratio, in ratio units.

    Rounding to whole pixels always costs a little; anything beyond about
    one pixel on the shorter axis means a real bug.
    """
    return abs(src_w / src_h - out_w / out_h)


def aspect_tolerance(out_w: int, out_h: int) -> float:
    return (out_w / out_h) / min(out_w, out_h)


def verify_written(
    path: Path, source: Size, pad: str, canvas: Size
) -> str | None:
    """Re-open a written file and confirm the photo kept its shape.

    This deliberately measures the file on disk rather than the numbers
    plan_resize returned. An earlier version compared plan_resize's output
    against its own input, so it re-derived one scale factor and then
    checked that scale factor against itself -- 39,601 generated plans
    produced zero failures because the branch was unreachable. A guarantee
    that cannot fail is not a guarantee.

    Returns a human-readable complaint, or None if the file is sound.
    """
    sw, sh = source
    with Image.open(path) as im:
        fw, fh = im.size

    if pad == "none":
        if abs(sw / sh - fw / fh) > aspect_tolerance(fw, fh):
            return f"{sw}x{sh} -> {fw}x{fh} (ratio changed)"
        return None

    # Padded output is canvas-shaped, so the photo's own ratio has to be
    # recovered from the un-padded region before it can be compared.
    if (fw, fh) != canvas:
        return f"expected {canvas[0]}x{canvas[1]} canvas, got {fw}x{fh}"
    box = content_box(path)
    if box is None:
        return "output is entirely black"
    x0, y0, x1, y1 = box
    pw, ph = x1 - x0, y1 - y0

    # Locating the photo inside the bars is approximate: a photo whose own
    # outer rows are dark reads a few pixels smaller than it is. One real
    # frame measured 840x860 against a planned 840x868. Propagate that
    # pixel uncertainty into the ratio rather than flagging it as drift --
    # a genuine stretch is off by tens of percent, not tenths.
    slack = (sw / sh) * EDGE_SLACK_PX * (1 / pw + 1 / ph)
    if abs(sw / sh - pw / ph) > slack:
        return (
            f"{sw}x{sh} -> photo region {pw}x{ph} "
            f"(ratio {pw / ph:.3f}, expected {sw / sh:.3f})"
        )
    return None


#: Luminance under which a written pixel counts as letterbox, not photo.
BAR_LEVEL = 16
#: Pixels of slop allowed when locating the photo inside the bars.
EDGE_SLACK_PX = 6


def content_box(path: Path) -> Rect | None:
    """Bounding box of the photo inside a letterboxed frame.

    Image.getbbox() is not usable here: it treats any non-zero pixel as
    content, and JPEG ringing around the photo edge lifts the bars off
    pure black, so it returns the whole canvas every time. Thresholding
    first is what makes the measurement mean anything.
    """
    with Image.open(path) as im:
        mask = im.convert("L").point(lambda v: 255 if v > BAR_LEVEL else 0)
        return mask.getbbox()


# --------------------------------------------------------------------------
# engines


def find_realesrgan(tools: Path = Path("tools")) -> Path | None:
    """Locate the upscaler binary, or None."""
    for c in (tools / BINARY_NAME, tools / BINARY_NAME / BINARY_NAME):
        if c.is_file():
            return c.resolve()
    found = shutil.which(BINARY_NAME)
    return Path(found) if found else None


def esrgan_upscale(im: Image.Image, binary: Path) -> Image.Image:
    """Run the model at its native 4x. The caller resamples to the target."""
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "in.png", Path(td) / "out.png"
        im.save(src)
        try:
            proc = subprocess.run(
                [str(binary), "-i", str(src), "-o", str(dst),
                 "-n", REALESRGAN_MODEL, "-s", str(REALESRGAN_NATIVE)],
                capture_output=True, text=True, cwd=binary.parent,
                timeout=ESRGAN_TIMEOUT,
            )
        except subprocess.TimeoutExpired as err:
            raise RuntimeError(
                f"{BINARY_NAME} exceeded {ESRGAN_TIMEOUT}s on one image"
            ) from err
        if proc.returncode != 0 or not dst.exists():
            raise RuntimeError(
                f"{BINARY_NAME} failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()[:300]}"
            )
        return Image.open(dst).convert("RGB")


def resolve_engine(
    name: str, tools: Path = Path("tools")
) -> tuple[str, Path | None]:
    """Return (engine_name, binary_or_None), handling 'auto'."""
    binary = find_realesrgan(tools)
    if name == "auto":
        return ("realesrgan", binary) if binary else ("pillow", None)
    if name == "realesrgan" and binary is None:
        raise SystemExit(
            f"{BINARY_NAME} not found. Install it with:\n"
            "    python3 setup_realesrgan.py"
        )
    # Report no binary for pillow, so the banner cannot claim one is in use.
    return name, (binary if name == "realesrgan" else None)


# --------------------------------------------------------------------------
# image pipeline


def frame(im: Image.Image, canvas: Size, mode: str) -> Image.Image:
    """Centre im on a fixed canvas. The photo itself is never altered."""
    if mode == "none":
        return im
    cw, ch = canvas
    if im.width > cw or im.height > ch:
        # "Framing pads, it never crops" is a documented invariant; pasting
        # an oversized photo would silently discard its edges.
        raise ValueError(
            f"photo {im.width}x{im.height} exceeds the {cw}x{ch} canvas"
        )
    bg = Image.new("RGB", (cw, ch), (0, 0, 0))
    bg.paste(im, ((cw - im.width) // 2, (ch - im.height) // 2))
    return bg


def process(
    im: Image.Image, target: Size, engine: str, binary: Path | None
) -> Image.Image:
    """Crop-free core: upscale to target, then sharpen."""
    tw, th = target
    if engine == "realesrgan" and (tw > im.width or th > im.height):
        im = esrgan_upscale(im, binary)
    return im.resize((tw, th), Image.LANCZOS).filter(
        ImageFilter.UnsharpMask(**UNSHARP)
    )


def validate_crop(crop: object, size: Size, name: str) -> Rect:
    """Check one crops.json entry, or raise ValueError naming the file.

    crops.json is documented as hand-editable, so it is untrusted input.
    Pillow pads an out-of-bounds crop with black rather than complaining,
    which would quietly invent pixels into a finished frame; a reversed
    rectangle raises a bare ValueError naming no file at all.
    """
    if (
        not isinstance(crop, (list, tuple))
        or len(crop) != 4
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in crop)
    ):
        raise ValueError(f"{name}: crop must be 4 integers, got {crop!r}")
    x0, y0, x1, y1 = crop
    w, h = size
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"{name}: empty crop {tuple(crop)} (needs x0<x1, y0<y1)")
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        raise ValueError(
            f"{name}: crop {tuple(crop)} falls outside the {w}x{h} image"
        )
    return x0, y0, x1, y1


def output_name(path: Path, taken: set[str]) -> str:
    """Output filename for one source, unique within a run.

    Everything is written as JPEG, so a naive stem + ".jpg" collapses
    a.jpg, a.png and a.jpeg onto one file and destroys two photos. The
    disambiguator is the source extension rather than a counter, so the
    mapping stays stable across runs instead of drifting to -2, -3 each
    time; photos.unique_path is deliberately not used here because it
    keys off what is already on disk.
    """
    base = f"{path.stem}.jpg"
    if base not in taken:
        taken.add(base)
        return base
    tag = path.suffix.lstrip(".").lower()
    candidate = f"{path.stem}-{tag}.jpg"
    n = 2
    while candidate in taken:
        candidate = f"{path.stem}-{tag}-{n}.jpg"
        n += 1
    taken.add(candidate)
    return candidate


def load(path: Path, crop: Rect | None = None) -> Image.Image:
    """Open, honour EXIF orientation, convert to RGB, apply an approved crop."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if crop is None:
        return im
    return im.crop(validate_crop(crop, im.size, path.name))


# --------------------------------------------------------------------------
# cli


def parse_size(s: str) -> Size:
    try:
        text_w, text_h = s.lower().split("x")
        w, h = int(text_w), int(text_h)
    except ValueError as err:
        raise argparse.ArgumentTypeError(
            f"expected WIDTHxHEIGHT, got {s!r}"
        ) from err
    if w < 1 or h < 1:
        raise argparse.ArgumentTypeError(f"size must be positive, got {s!r}")
    return w, h


def positive_scale(s: str) -> float:
    v = float(s)
    if v <= 0:
        raise argparse.ArgumentTypeError("max-scale must be greater than 0")
    return v


def positive_quality(s: str) -> int:
    q = int(s)
    if not 1 <= q <= 100:
        raise argparse.ArgumentTypeError("quality must be 1-100")
    return q


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("-i", "--input", type=Path, default=Path("originals"))
    ap.add_argument("-o", "--output", type=Path, default=Path("output"))
    ap.add_argument("-c", "--crops", type=Path, default=Path("crops.json"))
    ap.add_argument("--canvas", type=parse_size, default=(1920, 1080),
                    help="frame size, default 1920x1080")
    ap.add_argument("--pad", choices=("black", "none"), default="black",
                    help="black bars around the photo, or no canvas at all")
    ap.add_argument("--engine", choices=("auto", "pillow", "realesrgan"),
                    default="auto")
    ap.add_argument("--tools", type=Path, default=Path("tools"))
    ap.add_argument("--max-scale", type=positive_scale, default=4.0,
                    help="warn and clamp past this upscale factor")
    ap.add_argument("--quality", type=positive_quality, default=95)
    ap.add_argument("--review", type=Path, default=Path("review.html"))
    ap.add_argument("-n", "--dry-run", action="store_true")
    return ap


def process_one(
    path: Path,
    box: object,
    taken: set[str],
    args: argparse.Namespace,
    engine: str,
    binary: Path | None,
) -> tuple[dict[str, object], tuple[Path, Size, str] | None]:
    """Handle one photo. Returns (manifest row, written record or None)."""
    # Measure after exif_transpose: a rotated photo was labelled 400x300
    # on the review page when its oriented source is 300x400.
    oriented = load(path)
    src_w, src_h = oriented.size
    im = load(path, box)
    crop_w, crop_h = im.size

    tw, th, scale, clamped = plan_resize(
        crop_w, crop_h, args.canvas, args.max_scale
    )
    name = output_name(path, taken)
    print(
        f"{path.name:<14} {f'{src_w}x{src_h}':>10} "
        f"{(f'{crop_w}x{crop_h}' if box else '-'):>10} "
        f"{scale:>6.2f}x {f'{tw}x{th}':>11}"
        f"{' (clamped)' if clamped else ''}"
    )
    row = {
        "name": name, "source": path.name, "src_w": src_w, "src_h": src_h,
        "crop_w": crop_w, "crop_h": crop_h, "tw": tw, "th": th,
        "out_w": tw if args.pad == "none" else args.canvas[0],
        "out_h": th if args.pad == "none" else args.canvas[1],
        "scale": scale, "cropped": bool(box),
    }
    if args.dry_run:
        return row, None

    out = frame(process(im, (tw, th), engine, binary), args.canvas, args.pad)
    dest = args.output / name
    out.save(dest, quality=args.quality, subsampling=0, optimize=True)
    return row, (dest, (crop_w, crop_h), path.name)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Writing into the input directory would overwrite the originals with
    # upscaled frames. For a tool whose premise is that the sources are the
    # only surviving copies, that is the one unrecoverable mistake it can
    # make, so it is refused outright rather than warned about.
    if photos.same_directory(args.output, args.input):
        sys.exit(
            f"refusing to write into the input directory ({args.input}): "
            "this would overwrite your originals. Choose a different -o."
        )

    files = photos.iter_images(args.input)
    if not files:
        sys.exit(f"no images in {args.input}/ -- run extract_email.py first")

    try:
        crops = photos.load_crops(args.crops)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    if not crops:
        print(f"note: no crops loaded from {args.crops}", file=sys.stderr)

    engine, binary = resolve_engine(args.engine, args.tools)
    if engine == "pillow" and args.engine == "auto":
        print("note: Real-ESRGAN not installed, using pillow. For sharper "
              "results run:  python3 setup_realesrgan.py", file=sys.stderr)
    print(f"engine: {engine}" + (f" ({binary})" if binary else ""))

    if not args.dry_run:
        args.output.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    written: list[tuple[Path, Size, str]] = []
    print(f"\n{'file':<14} {'source':>10} {'crop':>10} {'scale':>7} {'output':>11}")
    print("-" * 60)

    taken: set[str] = set()
    failures: list[str] = []
    for path in files:
        try:
            row, record = process_one(
                path, crops.get(path.name), taken, args, engine, binary
            )
        except Exception as err:  # noqa: BLE001 - one bad file must not abort
            failures.append(f"{path.name}: {type(err).__name__}: {err}")
            print(f"{path.name:<14} SKIPPED -- {type(err).__name__}: {err}")
            continue
        rows.append(row)
        if record is not None:
            written.append(record)
    print("-" * 60)

    if args.dry_run:
        print(f"dry run -- {len(rows)} photos, nothing written")
        print("run without --dry-run to verify the written files")
        return 0

    # Verify against the files actually on disk, not against the plan.
    complaints = [
        f"{src_name} -> {dest.name}: {why}"
        for dest, source, src_name in written
        if (why := verify_written(dest, source, args.pad, args.canvas))
    ]
    if complaints:
        print("ASPECT RATIO DRIFT in written files:")
        for c in complaints:
            print("  " + c)
    else:
        print(f"verified {len(written)} written files: aspect ratio preserved")

    # Written even when some files failed: skipping the human-review step
    # because of one bad file is the worst possible response to a bad file.
    args.review.write_text(
        review.build(rows, args.input.name, args.output.name)
    )
    print(f"{len(rows)} photos -> {args.output}/")
    if failures:
        print(f"\n{len(failures)} file(s) could not be processed:")
        for f in failures:
            print("  " + f)
    print(f"review: open {args.review}")
    return 1 if (complaints or failures) else 0


if __name__ == "__main__":
    sys.exit(main())
