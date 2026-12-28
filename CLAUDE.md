# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

A four-stage pipeline that turns low-resolution photos out of an email
attachment into a uniform set of slideshow frames: extract → detect crops →
hand-adjust crops → upscale and frame.

It was written for a specific, unhappy case — family photos for a memorial
slideshow that had already been through several rounds of downscaling before
anyone asked for them. That context explains most of the design decisions
below, and should be preserved rather than optimised away.

## Hard rules

**Never commit photos.** This repository is public; the images it processes
are private family photographs. `.gitignore` blocks `originals/`, `output/`,
`*.jpg`, `*.eml` and friends. Do not relax those rules, do not add image
fixtures to the repo, and do not `git add -f` an image. Tests generate their
own synthetic images at runtime.

**Never upload the photos anywhere.** The review pages are deliberately plain
local HTML files, and the crop editor binds to `127.0.0.1`. Do not add
telemetry, cloud upscaling APIs, or a "share" feature.

**Use the project venv.** Always `./.venv/bin/python`, never bare `python3`
for anything that imports Pillow. The one exception is `extract_email.py`,
which is deliberately stdlib-only so it runs before the venv exists.

## Design invariants

These are load-bearing. Breaking one is a bug even if the tests pass.

1. **Aspect ratio is preserved by construction.** `plan_resize()` computes a
   single scale factor and applies it to both axes. Never compute width and
   height independently. `verify_written()` then re-opens every written file
   and measures it. Do not "simplify" that back into comparing `plan_resize`'s
   output against its own input — that was the original bug, and it made the
   failure branch unreachable for every possible input.

2. **The only pixels ever discarded are crops the user approved.** Framing
   pads, it never crops. There is no "fill the frame" mode, because that
   would silently cut content out of photos that cannot be re-shot.

3. **A missed crop is better than a wrong crop.** Leaving phone UI in a frame
   is embarrassing and fixable. Cropping someone's head out of the only
   surviving copy of a photo is neither. Every threshold in
   `detect_crops.py` is biased toward doing nothing, and `min_area` plus the
   aspect check exist to reject confident-but-wrong results.

4. **Black bars are solid black.** An earlier version filled the margins with
   a blurred enlargement of the photo. It was rejected: the frame should not
   invent imagery.

## Known limitations — do not "fix" these naively

`detect_crops.py` finds roughly the right region on about 11 of 13 real
screenshots and leaves slivers of phone UI behind. This is known. Three
approaches were tried and the history matters:

- **Uniform-margin trimming** false-positives on photographs. A photo opening
  on cloudless sky has a per-row stddev indistinguishable from a letterbox
  bar. Guarded against by requiring a matching band at *both* ends and by
  requiring the four corners to agree on a background colour.
  `test_flat_sky_at_top_only_is_not_a_letterbox` covers the *outcome*, but
  neither guard is individually pinned: disabling either one, or both, leaves
  the suite green. Treat them as under-tested, not tested.
- **Mid-tone masking** (chrome is white, letterbox is black, photos are
  mid-tone) fragments badly, because real photos contain plenty of near-black
  and near-white pixels. It also started cropping clean photos. Abandoned.
- **Layered background peeling** is what ships. It stalls on rows containing
  antialiased UI text, which is why slivers survive.

The accepted answer is `crop_editor.py`, not a better heuristic. If you are
tempted to tune thresholds, run the full test suite and check the negative
tests first — they encode real false positives.

Detector thresholds live in `DetectorConfig`, a frozen dataclass that
validates its own ranges and is exposed field-by-field on the CLI. Add a new
one there rather than as a module constant, with a docstring entry naming the
failure it prevents. Note that `_FLAT_DARK`, `_FLAT_LIGHT` and `_MIN_SPAN`
are still module literals and should move there; `_FLAT_DARK` was shown to
change real behaviour with the suite green.

## Layout

| File | Role |
|---|---|
| `extract_email.py` | `.eml` → `originals/`. Stdlib only. |
| `detect_crops.py` | Proposes crops → `crops.json`, `crops.html`. |
| `crop_editor.py` | Local drag-to-adjust editor; writes `crops.json`. |
| `upscale.py` | Crop, upscale, frame → `output/`, `review.html`. |
| `review.py` | Shared HTML/CSS for the review pages. |
| `photos.py` | Finding images on disk; filename-collision handling. |
| `setup_realesrgan.py` | Downloads and verifies the upscaler binary. |

`crops.json` is the contract between stages 2/3 and stage 4: a map of
filename → `[x0, y0, x1, y1]` or `null`. It is hand-editable and gitignored.

## Things that were already broken once

Each of these shipped, was caught in review, and is now covered by a test.
Do not reintroduce them:

- `glob("*.jpg")` in the pipeline stages. It skipped `.JPG`/`.jpeg`/`.png`,
  which `extract_email.py` happily writes. Use `photos.iter_images()`.
- Writing attachments at their given filename. Two distinct photos named
  `image.jpg` meant one silently overwrote the other while the manifest
  reported both. Use `photos.unique_path()`.
- An aspect-ratio check that compared a function's output to its own input.
- `review.build()` interpolating filenames into HTML without escaping, while
  `detect_crops.build_html()` escaped correctly.
- `crops.json` consumed without validation. Pillow pads an out-of-bounds crop
  with black rather than erroring, inventing pixels into a finished frame. Its
  top-level shape is checked too: it must be an object, not arbitrary JSON.
- Output filenames built as `path.stem + ".jpg"`. Every output is JPEG, so
  `a.jpg` and `a.png` collapsed onto one file and destroyed a photo -- the
  same clobbering bug as above, reintroduced in a second module that already
  imported the helper written to prevent it. Grep for the pattern before
  assuming a fix is global. Use `output_name()`.
- A per-file exception aborting the whole run, leaving `review.html` unwritten
  and the human-review step skipped. Both stages isolate per file, report what
  was skipped, and still write the page.
- Manifest counts derived from "does this row have a note". Renames and
  duplicates carry notes too, so kept photos were reported as discarded.
- Forcing a 404 by returning a path containing a NUL byte; it escaped as an
  uncaught ValueError on every browser's `/favicon.ico`.

## Mutation testing

Coverage is not the bar here; surviving faults are. Before claiming a guard
is tested, break it and confirm something goes red:

```sh
# flip a threshold, delete a check, then:
./.venv/bin/python -m pytest -x -q
```

An early pass found 13 of 14 introduced faults survived. Many are now
caught, but a later pass still found roughly half of a larger fault set
surviving -- concentrated in `detect_crops.py`, whose tests assert loose
outcomes on synthetic images. Do not treat a green suite as proof a guard
works. When you add a guard, add the test that kills its removal, and prove
it by removing it.

## Testing

```sh
./.venv/bin/python -m pytest tests/ -q
```

Source-scoped coverage; run the command rather than trusting a number here, no network, no fixtures on disk — `tests/conftest.py` synthesises
images. When adding tests for crop detection, add the negative case too:
"does this leave a real photograph alone" is the question that matters.

## Type hints

Every module uses `from __future__ import annotations` with modern builtin
generics (`tuple[int, int]`, `X | None`) while still targeting 3.9. Keep new
code annotated; `ruff` enforces the style via the `UP` rules.

## Style

Match what is there: stdlib-first, no framework, module-level functions over
classes, argparse CLIs with a `main(argv=None)` that returns an exit code.
Comments explain *why* a threshold or guard exists, usually by naming the
failure it prevents. Keep that — those comments are the record of what was
already tried.
