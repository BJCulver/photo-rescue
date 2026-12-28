#!/usr/bin/env python3
"""Detect phone-screenshot chrome and propose a crop for each photo.

    ./.venv/bin/python detect_crops.py

Writes crops.json (hand-editable) and crops.html (visual review page).
Writes no images, so it is cheap to re-run while tuning.

How this works, and why it is fussy
-----------------------------------
Screenshots arrive in three shapes: a bare photo letterboxed onto black; an
iOS Photos screenshot where white app chrome surrounds a dark viewer box that
itself letterboxes the photo; and one where the photo sits directly on white
chrome with no dark box at all.

So the rule is not "dark bars" but "uniform background bars", applied
repeatedly. Each layer samples the four corners of the current rectangle; if
they agree on a colour, that colour is the background, and any solid band of
it at the top *and* bottom (or left *and* right) is trimmed. Peeling to a
fixed point strips white chrome, then the dark letterbox inside it.

Two guards do the real work, because a wrong crop is worse than no crop:

* **Both sides required.** A band must appear at the top *and* the bottom to
  count as letterbox. A photo opening on 92 rows of cloudless sky has a
  per-row stddev indistinguishable from a bar, but nothing matches it at the
  bottom, so it is left alone.
* **Corners must agree.** That same photo has sky at the top and grass at the
  bottom, so no background colour is ever established for it.

Even so, this is a heuristic tuned against a small sample. It finds roughly
the right region on most screenshots and leaves slivers of UI behind. Treat
its output as a proposal: crop_editor.py is how you actually fix them.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable, Optional

from PIL import Image, ImageOps

import photos
import review

#: (x0, y0, x1, y1) in pixels, right/bottom exclusive, as Pillow's crop wants.
Rect = tuple[int, int, int, int]
Size = tuple[int, int]
Run = tuple[int, int]


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds for chrome detection.

    These were calibrated against 13 real iOS screenshots, which is not many.
    They are grouped here, rather than scattered as literals, so they can be
    overridden per call and from the command line without editing source.
    Each is expressed in units you can reason about, and names the failure it
    guards against.

    bg_tolerance:
        Luminance distance (0-255) within which a pixel counts as background.
        Too low and JPEG noise breaks up a flat bar; too high and dim photo
        content is absorbed into the background.
    corner_tolerance:
        How closely the four corners must agree before a background colour is
        accepted at all. This is the guard that spares photographs: one with
        sky above and grass below never establishes a background.
    band_fraction:
        Share of a row that must be background for it to count as a bar.
        Below 1.0 so antialiased clock and battery glyphs do not disqualify a
        status bar.
    min_band:
        Shortest run of rows accepted as a bar, in pixels. Filters noise.
    edge_zone:
        A bar must begin (or end) within this share of the frame from its
        edge, so a dark region mid-photo cannot read as letterbox.
    min_area:
        Reject a crop keeping less than this share of the original. Real
        screenshots in the calibration set kept 45-59%, so this has wide
        clearance; it catches detections that collapse onto a sliver.
    max_aspect:
        Reject results longer or thinner than this ratio.
    max_layers:
        Background colours to peel through. Two is the real-world case:
        white chrome, then the dark viewer box.
    max_peels:
        Iterations within one colour. App chrome is interrupted by rows of
        text, so each pass only reaches the next run.
    solid_fraction:
        Share of an edge line that must be flat black or flat white before
        the final cleanup removes it.
    """

    bg_tolerance: int = 26
    corner_tolerance: int = 22
    band_fraction: float = 0.90
    min_band: int = 6
    edge_zone: float = 0.45
    min_area: float = 0.14
    max_aspect: float = 4.0
    max_layers: int = 3
    max_peels: int = 24
    solid_fraction: float = 0.97

    def __post_init__(self) -> None:
        if not 0 < self.band_fraction <= 1:
            raise ValueError("band_fraction must be in (0, 1]")
        if not 0 < self.solid_fraction <= 1:
            raise ValueError("solid_fraction must be in (0, 1]")
        if not 0 < self.edge_zone < 0.5:
            raise ValueError("edge_zone must be in (0, 0.5)")
        if not 0 <= self.min_area < 1:
            raise ValueError("min_area must be in [0, 1)")
        if self.max_aspect <= 1:
            raise ValueError("max_aspect must exceed 1")
        if self.min_band < 1 or self.max_layers < 1 or self.max_peels < 1:
            raise ValueError("min_band, max_layers and max_peels must be >= 1")
        if not 0 <= self.bg_tolerance <= 255:
            raise ValueError("bg_tolerance must be in [0, 255]")
        if not 0 <= self.corner_tolerance <= 255:
            raise ValueError("corner_tolerance must be in [0, 255]")


DEFAULTS = DetectorConfig()

# Luminance bounds for the final cleanup: flatter than photographic content.
_FLAT_DARK = 50
_FLAT_LIGHT = 235

# A rect narrower or shorter than this is not worth continuing to peel.
_MIN_SPAN = 20


def runs_of(flags: Sequence[bool], min_len: int) -> list[Run]:
    """Maximal runs of True in flags, as [(start, end_inclusive)]."""
    out: list[Run] = []
    start: int | None = None
    for i, v in enumerate(flags):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i - 1))
            start = None
    if start is not None and len(flags) - start >= min_len:
        out.append((start, len(flags) - 1))
    return out


def background_level(
    px: Sequence[int], w: int, rect: Rect, cfg: DetectorConfig = DEFAULTS
) -> float | None:
    """Mean luminance of the background, or None if the corners disagree."""
    x0, y0, x1, y1 = rect
    # Sample at most a third of each axis, so images smaller than the probe
    # do not index past the end of the pixel buffer. A 2x2 image used to
    # raise IndexError here, and a 1xN one read the previous row via a
    # negative index before crashing.
    k = max(1, min(3, (x1 - x0 + 1) // 3, (y1 - y0 + 1) // 3))
    corners = []
    # rect is inclusive, so the far corner starts at x1 - k + 1. Using
    # x1 - k sampled a pixel short and never looked at the last row or
    # column -- in the guard the docs call load-bearing.
    far_x, far_y = x1 - k + 1, y1 - k + 1
    for cx, cy in ((x0, y0), (far_x, y0), (x0, far_y), (far_x, far_y)):
        vals = [px[y * w + x] for y in range(cy, cy + k) for x in range(cx, cx + k)]
        corners.append(sum(vals) / len(vals))
    if max(corners) - min(corners) > cfg.corner_tolerance:
        return None
    return sum(corners) / len(corners)


def trim_once(
    px: Sequence[int],
    w: int,
    rect: Rect,
    level: float,
    cfg: DetectorConfig = DEFAULTS,
) -> Rect:
    """Strip background bands from rect. Returns a rect, possibly unchanged."""
    x0, y0, x1, y1 = rect

    def is_bg(x: int, y: int) -> bool:
        return abs(px[y * w + x] - level) <= cfg.bg_tolerance

    def squeeze(lo: int, hi: int, frac_at: Callable[[int], float]) -> Run:
        """Trim a band from both ends of [lo, hi], or return it unchanged."""
        flags = [frac_at(i) >= cfg.band_fraction for i in range(lo, hi + 1)]
        bands = runs_of(flags, cfg.min_band)
        span = hi - lo + 1
        head = next((b for b in bands if b[0] <= span * cfg.edge_zone), None)
        tail = next(
            (b for b in reversed(bands) if b[1] >= span * (1 - cfg.edge_zone)),
            None,
        )
        # Both ends required: one-sided uniformity is usually sky or a wall.
        if head is None or tail is None or head is tail:
            return lo, hi
        return lo + head[1] + 1, lo + tail[0] - 1

    ny0, ny1 = squeeze(
        y0, y1,
        lambda y: sum(is_bg(x, y) for x in range(x0, x1 + 1)) / (x1 - x0 + 1),
    )
    if ny1 - ny0 < _MIN_SPAN:
        return rect
    nx0, nx1 = squeeze(
        x0, x1,
        lambda x: sum(is_bg(x, y) for y in range(ny0, ny1 + 1)) / (ny1 - ny0 + 1),
    )
    if nx1 - nx0 < _MIN_SPAN:
        return (x0, ny0, x1, ny1)
    return (nx0, ny0, nx1, ny1)


def shave_solid_edges(
    px: Sequence[int], w: int, rect: Rect, cfg: DetectorConfig = DEFAULTS
) -> Rect:
    """Peel remaining flat black or white edge lines, one at a time.

    The layered peel stops at the first row of chrome it cannot classify,
    which tends to leave a thin band of letterbox behind. Only lines that are
    essentially a single flat tone are removed, so this cannot eat into
    photographic content.
    """
    x0, y0, x1, y1 = rect

    def flat(vals: list[int]) -> bool:
        n = len(vals)
        return (
            sum(v < _FLAT_DARK for v in vals) >= n * cfg.solid_fraction
            or sum(v > _FLAT_LIGHT for v in vals) >= n * cfg.solid_fraction
        )

    changed = True
    while changed and x1 - x0 > _MIN_SPAN and y1 - y0 > _MIN_SPAN:
        changed = False
        if flat([px[y0 * w + x] for x in range(x0, x1 + 1)]):
            y0 += 1
            changed = True
        if flat([px[y1 * w + x] for x in range(x0, x1 + 1)]):
            y1 -= 1
            changed = True
        if flat([px[y * w + x0] for y in range(y0, y1 + 1)]):
            x0 += 1
            changed = True
        if flat([px[y * w + x1] for y in range(y0, y1 + 1)]):
            x1 -= 1
            changed = True
    return (x0, y0, x1, y1)


def detect_crop(
    path: Path, cfg: DetectorConfig = DEFAULTS
) -> tuple[Rect | None, str]:
    """Propose a crop for one image. Returns (rect, note) or (None, reason)."""
    # exif_transpose here because upscale.load() transposes before it
    # crops. Measuring in the raw space and cropping in the oriented one
    # lands the rectangle on the wrong part of a rotated photo -- and for
    # orientation 3 (180 degrees) the dimensions match, so no bounds check
    # can catch it.
    with Image.open(path) as opened:
        im = ImageOps.exif_transpose(opened).convert("L")
    w, h = im.size
    px = list(im.getdata())

    # One layer per background colour. App chrome is white but interrupted by
    # clock, battery and toolbar glyphs, so a single peel only reaches the
    # next run of text; hold the colour fixed and peel to a fixed point before
    # re-deriving it for the layer underneath.
    rect: Rect = (0, 0, w - 1, h - 1)
    for _ in range(cfg.max_layers):
        level = background_level(px, w, rect, cfg)
        if level is None:
            break
        for _ in range(cfg.max_peels):
            nxt = trim_once(px, w, rect, level, cfg)
            if nxt == rect:
                break
            rect = nxt

    if rect == (0, 0, w - 1, h - 1):
        return None, "no chrome found"

    x0, y0, x1, y1 = shave_solid_edges(px, w, rect, cfg)
    cw, ch = x1 - x0 + 1, y1 - y0 + 1

    if cw * ch < w * h * cfg.min_area:
        return None, f"crop too small ({cw}x{ch})"
    aspect = cw / ch
    if aspect > cfg.max_aspect or aspect < 1 / cfg.max_aspect:
        return None, f"implausible aspect ({aspect:.2f})"

    pct = 100 * cw * ch / (w * h)
    return (x0, y0, x1 + 1, y1 + 1), f"{w}x{h} -> {cw}x{ch} ({pct:.0f}% kept)"


# --------------------------------------------------------------------------
# review page

CROP_CSS = """
 .grid{display:grid;gap:20px;padding:0;
   grid-template-columns:repeat(auto-fill,minmax(210px,1fr))}
 figure.skip{opacity:.5}
 .wrap{position:relative;width:100%;background:#0b0b0c;border-radius:6px;
   overflow:hidden}
 .wrap img{width:100%;height:100%;display:block;object-fit:contain;
   image-rendering:pixelated}
 .box{position:absolute;border:2px solid #39e07a;
   box-shadow:0 0 0 9999px rgba(0,0,0,.62);pointer-events:none}
"""

Result = tuple[str, Size, Optional[Rect], str]


def build_html(results: Sequence[Result], src_dir: str) -> str:
    """Review page: each photo with its proposed crop drawn over it."""
    cards = []
    for name, (w, h), crop, note in results:
        box = ""
        if crop:
            x0, y0, x1, y1 = crop
            box = (
                f'<div class="box" style="left:{100*x0/w}%;top:{100*y0/h}%;'
                f'width:{100*(x1-x0)/w}%;height:{100*(y1-y0)/h}%"></div>'
            )
        cards.append(
            f'<figure class="{"crop" if crop else "skip"}">'
            f'<div class="wrap" style="aspect-ratio:{w}/{h}">'
            f'<img src="{html.escape(src_dir, True)}/'
            f'{html.escape(name, True)}" alt="">{box}</div>'
            f"<figcaption><b>{html.escape(name)}</b><br>"
            f"{html.escape(note)}</figcaption></figure>"
        )

    n = sum(1 for r in results if r[2])
    return (
        '<!doctype html><meta charset="utf-8"><title>Crop review</title>'
        f"<style>{review.BASE_CSS}{CROP_CSS}</style>"
        f"<h1>Crop review &mdash; {n} of {len(results)} photos</h1>"
        '<p class="lede">Green boxes are what will be kept; everything dimmed '
        "around a box gets discarded. <b>Check that no box clips a face or the "
        "top of a head.</b> These are proposals only &mdash; run "
        "<code>crop_editor.py</code> to drag them into place. Faded cards are "
        "being left alone.</p>"
        f'<div class="grid">{"".join(cards)}</div>'
    )


# --------------------------------------------------------------------------
# cli


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("-i", "--input", type=Path, default=Path("originals"))
    ap.add_argument("-j", "--json", type=Path, default=Path("crops.json"))
    ap.add_argument("--html", type=Path, default=Path("crops.html"))
    ap.add_argument("--redetect", action="store_true",
                    help="re-detect every crop, discarding any you adjusted "
                         "by hand (default: keep what crops.json already has)")

    # Every threshold is overridable, so tuning for a different phone or app
    # does not mean editing source.
    tune = ap.add_argument_group(
        "detector thresholds",
        "Defaults were calibrated on a small sample; see DetectorConfig.",
    )
    for f in fields(DetectorConfig):
        tune.add_argument(
            f"--{f.name.replace('_', '-')}",
            type=type(f.default),
            default=f.default,
            metavar=type(f.default).__name__.upper(),
            help=f"default: {f.default}",
        )
    return ap


def config_from_args(args: argparse.Namespace) -> DetectorConfig:
    return DetectorConfig(
        **{f.name: getattr(args, f.name) for f in fields(DetectorConfig)}
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = config_from_args(args)
    except ValueError as err:
        raise SystemExit(f"bad threshold: {err}") from err

    files = photos.iter_images(args.input)
    if not files:
        raise SystemExit(
            f"no images in {args.input}/ -- run extract_email.py first"
        )

    try:
        existing = photos.load_crops(args.json)
    except ValueError as err:
        raise SystemExit(str(err)) from err

    results: list[Result] = []
    failures: list[str] = []
    carried: dict[str, object] = {}
    for p in files:
        # One unreadable file must not cost the user the review page.
        try:
            with Image.open(p) as opened:
                dims = ImageOps.exif_transpose(opened).size
            if not args.redetect and p.name in existing:
                crop, note = existing[p.name], "kept from crops.json"
            else:
                crop, note = detect_crop(p, cfg)
        except Exception as err:  # noqa: BLE001
            failures.append(f"{p.name}: {type(err).__name__}: {err}")
            print(f"     {p.name:<14} SKIPPED -- {type(err).__name__}: {err}")
            # Carry the existing entry forward. Dropping it would silently
            # delete a hand-made crop because the file happened to be
            # unreadable on this run, and the .bak only saves you once.
            if p.name in existing:
                carried[p.name] = existing[p.name]
            continue
        results.append((p.name, dims, crop, note))
        print(f"{'CROP' if crop else '    '} {p.name:<14} {note}")

    if args.json.exists():
        backup = args.json.with_suffix(".json.bak")
        backup.write_text(args.json.read_text())
        print(f"\nprevious {args.json} saved to {backup}")

    payload: dict[str, object] = {
        name: (list(c) if c else None) for name, _, c, _ in results
    }
    payload.update(carried)
    args.json.write_text(json.dumps(payload, indent=2) + "\n")
    args.html.write_text(build_html(results, args.input.name))

    n = sum(1 for r in results if r[2])
    print(f"\n{n} crops proposed, {len(results) - n} left alone")
    print(f"wrote {args.json} and {args.html}")
    if failures:
        print(f"\n{len(failures)} file(s) could not be read:")
        for f in failures:
            print("  " + f)
    print("\nAdjust them by hand:  ./.venv/bin/python crop_editor.py")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
