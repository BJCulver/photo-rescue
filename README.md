# Photo rescue for a memorial slideshow

> **Scope: a one-day proof of concept.** Built to solve one problem once,
> for one person. Not production software, not actively maintained, and not
> an example of systems design — it is a batch script with tests.

Turns a folder of small, heavily-compressed photos — the kind that arrive as
email attachments after being forwarded, screenshotted and re-shared a few
times — into a uniform set of 1920×1080 slideshow frames.

It extracts images from a `.eml`, crops phone-screenshot chrome off the ones
that need it, upscales with [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN),
and frames everything to a consistent size without ever distorting or
silently cropping a photo.

I wrote this to prepare photos for a family member's funeral. The constraints
that shaped it are specific to that: the source files were the only copies
available, nobody could be asked to go find better ones, and a mistake that
quietly cut someone out of a frame would not be noticed until the service.

**How this was built.** In a day, pair-programming with Claude Code, against
a real inbox of 36 photos. The first commit is squashed because that is
honestly what happened — the detector iterations described below took place in
one working session, not across weeks. The commits after it are review
rounds: the project was handed to reviewers who were told to find reasons to
reject it, and they found real defects, including a path by which the tool
could overwrite the originals it exists to protect. The problem framing, the
measurements, and the calls about what was good enough are mine; a lot of the
typing is not.

The numbers describing the source photos come from that private set and
cannot be reproduced from this repo. Treat them as context for the decisions,
not as benchmarks.

---

## Why it exists

The photos I was given were between 0.01 and 0.48 megapixels — 25× to 100×
smaller than a phone original. Measured from the JPEG headers:

| Long edge | Count |
|---|---|
| 400 px | 19 |
| 533 px | 1 |
| 640 px | 12 |
| 800 px | 1 |
| 865 px | 2 |
| 100 px | 1 (an avatar, not a photo) |

That is 36 attachments: 34 photos, plus the avatar and a mail-client
thumbnail that get set aside.

EXIF was stripped from 35 of 36 files, and a third of them had the exact
aspect ratio of an iPhone screen — they were *screenshots of photos*, complete
with status bar, timestamp and toolbar. Asking the sender to resend at full
size would not have recovered those; the detail was gone several steps before
the email existed.

That is the situation this handles: **the files you have are the files you
get.**

## What it can and cannot do

Good for a **1080p slideshow**. Not good for anything printed.

A 400×300 source is a 1.3″ × 1.0″ print at 300 DPI. An 8×10 needs 2400×3000
pixels and no upscaler invents that from 0.12 MP. Don't target 4K either — a
400×300 source needs 7.2× to fill a 4K frame and turns to mush. 1080p needs
about 3.6×, which Real-ESRGAN handles respectably.

## Setup

Everything installs into a project-local `.venv/`. Nothing touches system
Python.

```sh
python3 -m venv .venv
./.venv/bin/pip install -e .
python3 setup_realesrgan.py          # optional but recommended, ~50 MB
```

`setup_realesrgan.py` downloads the upstream macOS release, verifies its
SHA-256, unpacks it into `tools/`, and clears the Gatekeeper quarantine flag.
The release is a universal binary, so it runs natively on Apple Silicon — no
PyTorch, no Rosetta. Roughly 7 seconds per photo on an M1.

Without it everything still works; `upscale.py` falls back to Lanczos
resampling and says so.

## Usage

```sh
# 1. unpack the email (stdlib only — runs before the venv exists)
python3 extract_email.py ~/Downloads/Photos.eml

# 2. propose crops for the screenshots
./.venv/bin/python detect_crops.py

# 3. fix them by hand — opens a browser, drag a box, press Save
./.venv/bin/python crop_editor.py

# 4. upscale and frame
./.venv/bin/python upscale.py
open review.html
```

Step 3 is not optional busywork — see [Cropping](#cropping) below.

Already have a folder of images? Skip step 1 and drop them in `originals/`.

### Options

```sh
./.venv/bin/python upscale.py --dry-run           # print the plan, write nothing
./.venv/bin/python upscale.py --engine pillow     # skip Real-ESRGAN
./.venv/bin/python upscale.py --pad none          # no uniform canvas
./.venv/bin/python upscale.py --canvas 1280x720
./.venv/bin/python upscale.py --max-scale 3       # clamp the worst upscales harder
```

## How it works

**Extraction** walks the MIME tree with the stdlib `email` module, decodes
RFC 2047 filenames (`=?UTF-8?b?UGljODQuanBn?=` → `Pic84.jpg`), deduplicates by
SHA-256, and sets aside anything that is clearly not a photo — tiny avatars,
mail-client thumbnails — in `originals/_excluded/` rather than deleting it.

**Cropping** peels uniform background bands inward, one background colour at
a time, so it can strip white app chrome and then the dark letterbox nested
inside it. See below for why this is harder than it sounds.

**Upscaling** runs Real-ESRGAN at its native 4×, resamples down to the target
with Lanczos, then applies an unsharp mask with `threshold=3` — which leaves
flat areas alone, so the JPEG blocking these files carry in skies and walls
isn't amplified into visible noise.

**Framing** centres the photo on a solid black canvas. It pads; it never
crops.

### Aspect ratio

Preserved by construction: `plan_resize()` computes one scale factor and
applies it to both axes — width and height are never computed independently.

That alone is just an assertion, so every run also **re-opens each written
file**, locates the photo inside its black bars, and compares the measured
ratio against the source. An earlier version compared `plan_resize`'s output
against its own input — it re-derived one scale factor and then checked that
factor against itself, so the failure branch was unreachable and no input
could ever trip it. A guarantee that cannot fail is not a guarantee. The
current check is tested against a deliberately stretched image, and
`upscale.py` exits non-zero if any written file drifts.

### Cropping

This is the part that didn't fully work, and the README should say so.

Automatic detection finds roughly the right region on 11 of 13 real
screenshots but leaves slivers of phone UI behind. Three approaches were
tried:

- **Uniform-margin trimming** false-positives on photographs. One photo in my
  set opened on 92 rows of cloudless blue sky with a per-row standard
  deviation under 12 — indistinguishable from a letterbox bar. Naive trimming
  would have thrown away a third of the image.
- **Mid-tone masking** (chrome is white, letterbox is black, photos are
  mid-tone) fragments, because real photos contain plenty of near-black and
  near-white pixels. It also started cropping clean photos.
- **Layered background peeling** is what ships. It stalls on rows containing
  antialiased UI text, which is why slivers survive.

The detector's ten thresholds live in a frozen, self-validating
`DetectorConfig` dataclass and are all exposed as CLI flags, so tuning for a
different phone or app does not mean editing source:

```sh
./.venv/bin/python detect_crops.py --band-fraction 0.85 --min-area 0.2
```

But rather than keep tuning thresholds against a dataset of 13, the answer is
`crop_editor.py`: a local page where you drag a rectangle over each photo and
press Save. It writes `crops.json`, which survives re-running everything else.
A few seconds per photo, and it is *correct*, which a heuristic was not going
to be.

The guiding rule throughout: **a missed crop is better than a wrong crop.**
Leaving phone UI in a frame is embarrassing and fixable. Cropping someone's
head out of the only surviving copy of a photo is neither.

## A caution about AI upscaling

Real-ESRGAN reconstructs detail by inference. On faces that means it can
subtly change what someone looked like — which, for a memorial, matters more
than sharpness.

This pipeline deliberately does **not** apply face-specific restoration
(GFPGAN, CodeFormer), which is far more aggressive. `review.html` puts every
original beside its result at true pixel size so you can check before anything
is shown to anyone.

## Tests

```sh
./.venv/bin/pip install -e ".[dev]"
./.venv/bin/python -m pytest
./.venv/bin/python -m pytest --cov --cov-report=term
```

No network and no image fixtures on disk — `tests/conftest.py` synthesises
what it needs. Coverage is scoped to source; counting the test files would
inflate it, since they are 100% covered by construction. The numbers change,
so run the command rather than trusting a figure written here.

The suite is maintained by **mutation testing**: break a guard on purpose and
check that something goes red. That is how most of these tests came to exist,
after a review showed that deleting a guard often changed nothing. Faults that
are now caught include:

| deliberate fault | caught by |
|---|---|
| output filenames collide, destroying a photo | `test_same_stem_different_extensions_do_not_collide` |
| writing output into the input directory | `test_refuses_output_equal_to_input` |
| crop editor serves the project root, not just images | `test_refuses_anything_outside_img` |
| crop editor accepts a write with no token | `test_rejects_a_post_without_the_token` |
| installer skips SHA-256 verification | `test_refuses_a_bad_checksum` |
| unsharp `threshold` 3 → 0 | `test_threshold_is_not_zero` |
| EXIF orientation ignored | `test_rotates_a_sideways_photo` |
| re-running discards hand-made crops | `test_hand_edited_crops_survive_a_rerun` |

**What is not well covered**, so you do not have to find out by reading:

- **The crop detector's internals.** Its tests assert outcomes on synthetic
  images with several pixels of tolerance, loose enough that many internal
  changes still pass — off-by-ones in the band arithmetic, the
  corner-agreement guard, and the both-ends requirement are not individually
  pinned. The mitigation is `crop_editor.py` and human review, not the tests.
- **Three tuning constants in `upscale.py`**: `EDGE_SLACK_PX`,
  `aspect_tolerance` and the JPEG `subsampling` setting. A reviewer loosened
  the drift tolerance sevenfold and turned chroma subsampling back on, both
  with a green suite. An earlier version of this section named only the
  detector, which pointed at the wrong module — `upscale.py` decides whether
  a frame is correct, so its unpinned parameters matter more.

Also not covered, because it is genuinely hard to test: `verify_written`
checks the *shape* of the photo region, not its placement or content. A frame
pasted at the wrong offset would pass.

## Privacy

This repo is public; the photos are not. `.gitignore` blocks `originals/`,
`output/`, `*.jpg`, `*.eml` and the generated review pages. Nothing is ever
uploaded: the review pages are plain local files, and the crop editor binds to
`127.0.0.1`, serves only the image directory (not the project root), and gates
writes on a per-run token so another page in the same browser cannot overwrite
your crops.

If you fork this, check `git status` before your first push.

## Requirements

macOS (the Real-ESRGAN binary is macOS-only; everything else is portable),
Python 3.9+, Pillow. Real-ESRGAN is optional.

## License

MIT.
