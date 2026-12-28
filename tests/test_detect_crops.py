"""Crop detection.

The important tests here are the negative ones. A missed crop leaves phone
UI in a slideshow, which is embarrassing; a wrong crop silently removes part
of someone's face from the only copy of a photo, which is not recoverable.
"""

import dataclasses
import pathlib

import pytest
from conftest import noise
from PIL import Image

import detect_crops as dc


def noise_image(w, h, **kw):
    return noise(w, h, **kw)


def tmp_image(im, name="x.jpg"):
    import tempfile
    path = pathlib.Path(tempfile.mkdtemp()) / name
    im.save(path, quality=95)
    return path


class TestRunsOf:
    def test_finds_a_run(self):
        assert dc.runs_of([False, True, True, True, False], 2) == [(1, 3)]

    def test_ignores_short_runs(self):
        assert dc.runs_of([True, True, False], 5) == []

    def test_run_touching_the_end_is_closed(self):
        assert dc.runs_of([False, True, True, True], 2) == [(1, 3)]

    def test_multiple_runs(self):
        flags = [True] * 3 + [False] * 3 + [True] * 3
        assert dc.runs_of(flags, 2) == [(0, 2), (6, 8)]

    def test_empty(self):
        assert dc.runs_of([], 1) == []


class TestLetterbox:
    def test_detects_black_letterbox(self, screenshot):
        crop, note = dc.detect_crop(
            screenshot(photo_box=(0, 150, 296, 450), bg=(0, 0, 0))
        )
        assert crop is not None, note
        x0, y0, x1, y1 = crop
        assert y0 == pytest.approx(150, abs=6)
        assert y1 == pytest.approx(450, abs=6)

    def test_detects_white_chrome(self, screenshot):
        crop, note = dc.detect_crop(
            screenshot(photo_box=(0, 150, 296, 450), bg=(255, 255, 255))
        )
        assert crop is not None, note
        assert crop[1] == pytest.approx(150, abs=6)

    def test_trims_pillarbox_columns(self, screenshot):
        crop, note = dc.detect_crop(
            screenshot(photo_box=(60, 150, 236, 450), bg=(0, 0, 0))
        )
        assert crop is not None, note
        assert crop[0] == pytest.approx(60, abs=8)
        assert crop[2] == pytest.approx(236, abs=8)

    def test_crop_lies_inside_the_image(self, screenshot):
        path = screenshot()
        crop, _ = dc.detect_crop(path)
        w, h = Image.open(path).size
        x0, y0, x1, y1 = crop
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h


class TestLeavesRealPhotosAlone:
    """Regression tests. Each of these was an actual false positive."""

    def test_plain_photo_is_not_cropped(self, tmp_path, photo):
        p = tmp_path / "plain.jpg"
        photo(400, 300).save(p, quality=95)
        assert dc.detect_crop(p)[0] is None

    def test_flat_sky_at_top_only_is_not_a_letterbox(self, tmp_path, photo):
        # The original bug: a photo opening on 92 rows of cloudless sky has a
        # per-row stddev indistinguishable from a letterbox bar. What saves it
        # is that there is no matching band at the bottom.
        im = Image.new("RGB", (400, 400), (150, 190, 235))
        im.paste(photo(400, 280, base=(90, 120, 70)), (0, 120))
        p = tmp_path / "sky.jpg"
        im.save(p, quality=95)
        assert dc.detect_crop(p)[0] is None

    def test_dark_content_at_both_edges_is_not_a_letterbox(self, tmp_path, photo):
        # Dark clothing top and bottom is not chrome: it is busy, not flat.
        im = Image.new("RGB", (400, 400))
        im.paste(photo(400, 80, base=(20, 20, 24), spread=14), (0, 0))
        im.paste(photo(400, 240), (0, 80))
        im.paste(photo(400, 80, base=(20, 20, 24), spread=14), (0, 320))
        p = tmp_path / "dark.jpg"
        im.save(p, quality=95)
        crop, _ = dc.detect_crop(p)
        assert crop is None or (crop[3] - crop[1]) > 200

    def test_rejects_a_crop_that_keeps_almost_nothing(self, tmp_path, photo):
        im = Image.new("RGB", (400, 600), (0, 0, 0))
        im.paste(photo(60, 40), (170, 280))  # a sliver, far under MIN_AREA
        p = tmp_path / "sliver.jpg"
        im.save(p, quality=95)
        assert dc.detect_crop(p)[0] is None

    def test_rejects_implausible_aspect_ratio(self, tmp_path, photo):
        # Must be large enough to clear min_area, so that max_aspect is the
        # branch that actually fires -- an earlier version of this test
        # exited via min_area and left max_aspect completely uncovered.
        im = Image.new("RGB", (900, 500), (0, 0, 0))
        im.paste(photo(880, 90), (10, 205))
        p = tmp_path / "strip.jpg"
        im.save(p, quality=95)
        crop, note = dc.detect_crop(p)
        assert crop is None
        assert "aspect" in note, f"wrong rejection path: {note}"

    def test_max_aspect_guard_is_load_bearing(self, tmp_path, photo):
        # Same image passes once the guard is relaxed, proving the guard
        # is what rejected it rather than some other check.
        im = Image.new("RGB", (900, 500), (0, 0, 0))
        im.paste(photo(880, 90), (10, 205))
        p = tmp_path / "strip.jpg"
        im.save(p, quality=95)
        assert dc.detect_crop(p)[0] is None
        relaxed = dc.DetectorConfig(max_aspect=20.0)
        assert dc.detect_crop(p, relaxed)[0] is not None


class TestDegenerateImages:
    """background_level probes a 3x3 corner; smaller images used to crash."""

    @pytest.mark.parametrize("size", [(1, 1), (2, 2), (3, 3), (1, 400), (400, 2)])
    def test_does_not_raise(self, tmp_path, size):
        p = tmp_path / f"{size[0]}x{size[1]}.jpg"
        Image.new("RGB", size, (5, 5, 5)).save(p)
        crop, _ = dc.detect_crop(p)
        assert crop is None


class TestDetectorConfig:
    def test_default_min_area_accepts_a_realistic_screenshot(self):
        # Behavioural version of "min_area < 0.45": a letterboxed photo
        # keeping ~45% of its pixels must survive the area guard. The old
        # test asserted 0.14 < 0.45, which no code change could break.
        im = Image.new("RGB", (296, 640), (0, 0, 0))
        im.paste(noise_image(296, 288), (0, 176))
        path = tmp_image(im)
        crop, note = dc.detect_crop(path)
        assert crop is not None, note

    def test_is_immutable(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            dc.DEFAULTS.min_area = 0.9

    @pytest.mark.parametrize("bad", [
        {"band_fraction": 0.0}, {"band_fraction": 1.5},
        {"edge_zone": 0.5}, {"edge_zone": 0.0},
        {"min_area": 1.0}, {"min_area": -0.1},
        {"max_aspect": 1.0}, {"min_band": 0},
        {"max_layers": 0}, {"max_peels": 0},
        {"bg_tolerance": 256}, {"corner_tolerance": -1},
        {"solid_fraction": 0.0},
    ])
    def test_rejects_out_of_range_values(self, bad):
        with pytest.raises(ValueError):
            dc.DetectorConfig(**bad)

    def test_band_fraction_tolerates_a_status_bar(self):
        # Behavioural version of "0.80 <= band_fraction < 1.0": a bar
        # speckled with clock/battery glyphs must still read as a bar.
        im = Image.new("RGB", (296, 640), (255, 255, 255))
        im.paste(noise_image(296, 300), (0, 170))
        for x in range(10, 60, 4):          # ~4% of the row, like a clock
            im.putpixel((x, 6), (0, 0, 0))
            im.putpixel((x, 633), (0, 0, 0))
        path = tmp_image(im)
        crop, note = dc.detect_crop(path)
        assert crop is not None, note

    def test_thresholds_are_injectable(self, screenshot):
        # The whole point of the dataclass: tune without editing source.
        path = screenshot(photo_box=(0, 150, 296, 450), bg=(0, 0, 0))
        assert dc.detect_crop(path)[0] is not None
        strict = dc.DetectorConfig(min_area=0.99)
        assert dc.detect_crop(path, strict)[0] is None

    def test_cli_exposes_every_threshold(self):
        parser = dc.build_parser()
        flags = {a.dest for a in parser._actions}
        assert {f.name for f in dataclasses.fields(dc.DetectorConfig)} <= flags
