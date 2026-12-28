"""The resize planner and framing. Aspect ratio is the invariant that matters."""

import argparse

import pytest
from PIL import Image

import upscale


class TestPlanResize:
    @pytest.mark.parametrize("w,h", [
        (400, 300), (296, 640), (800, 600), (400, 267), (1, 1), (3000, 17),
    ])
    def test_preserves_aspect_ratio(self, w, h):
        tw, th, _, _ = upscale.plan_resize(w, h, (1920, 1080))
        drift = upscale.aspect_drift(w, h, tw, th)
        assert drift <= upscale.aspect_tolerance(tw, th)

    @pytest.mark.parametrize("w,h", [(400, 300), (296, 640), (800, 600)])
    def test_fits_inside_canvas(self, w, h):
        tw, th, _, _ = upscale.plan_resize(w, h, (1920, 1080))
        assert tw <= 1920 and th <= 1080

    def test_touches_at_least_one_edge(self):
        # A "fit" that leaves slack on both axes is wasting resolution.
        tw, th, _, _ = upscale.plan_resize(400, 300, (1920, 1080))
        assert tw == 1920 or th == 1080

    def test_scale_is_uniform_on_both_axes(self):
        tw, th, scale, _ = upscale.plan_resize(400, 300, (1920, 1080))
        assert tw == pytest.approx(400 * scale, abs=1)
        assert th == pytest.approx(300 * scale, abs=1)

    def test_max_scale_clamps_and_reports(self):
        tw, th, scale, clamped = upscale.plan_resize(
            100, 100, (1920, 1080), max_scale=4.0
        )
        assert clamped and scale == 4.0 and (tw, th) == (400, 400)

    def test_clamped_result_still_preserves_ratio(self):
        tw, th, _, _ = upscale.plan_resize(400, 267, (1920, 1080), max_scale=4.0)
        assert upscale.aspect_drift(400, 267, tw, th) <= upscale.aspect_tolerance(tw, th)

    def test_no_clamp_when_under_limit(self):
        _, _, scale, clamped = upscale.plan_resize(
            800, 600, (1920, 1080), max_scale=4.0
        )
        assert not clamped and scale == pytest.approx(1.8)

    def test_downscale_is_allowed(self):
        tw, th, scale, _ = upscale.plan_resize(4000, 3000, (1920, 1080))
        assert scale < 1 and (tw, th) == (1440, 1080)

    def test_never_returns_zero_dimension(self):
        tw, th, _, _ = upscale.plan_resize(5000, 2, (1920, 1080))
        assert tw >= 1 and th >= 1


class TestFrame:
    def test_black_pads_to_exact_canvas(self):
        out = upscale.frame(Image.new("RGB", (1440, 1080)), (1920, 1080), "black")
        assert out.size == (1920, 1080)

    def test_black_centres_the_photo(self):
        src = Image.new("RGB", (1000, 1080), (255, 0, 0))
        out = upscale.frame(src, (1920, 1080), "black")
        assert out.getpixel((10, 540)) == (0, 0, 0)        # left bar
        assert out.getpixel((960, 540)) == (255, 0, 0)     # photo
        assert out.getpixel((1910, 540)) == (0, 0, 0)      # right bar

    def test_bars_are_pure_black_not_derived_from_photo(self):
        src = Image.new("RGB", (400, 1080), (200, 120, 60))
        out = upscale.frame(src, (1920, 1080), "black")
        assert out.getpixel((5, 5)) == (0, 0, 0)

    def test_none_leaves_image_untouched(self):
        src = Image.new("RGB", (1440, 1080))
        assert upscale.frame(src, (1920, 1080), "none").size == (1440, 1080)

    def test_framing_never_rescales_the_photo(self):
        src = Image.new("RGB", (640, 480), (12, 34, 56))
        out = upscale.frame(src, (1920, 1080), "black")
        # The pasted region must be pixel-identical, not resampled.
        assert out.crop((640, 300, 1280, 780)).tobytes() == src.tobytes()


class TestEngineResolution:
    def test_auto_falls_back_to_pillow(self, tmp_path):
        assert upscale.resolve_engine("auto", tmp_path) == ("pillow", None)

    def test_explicit_realesrgan_fails_loudly_when_missing(self, tmp_path):
        with pytest.raises(SystemExit, match="setup_realesrgan"):
            upscale.resolve_engine("realesrgan", tmp_path)

    def test_auto_prefers_realesrgan_when_present(self, tmp_path):
        binary = tmp_path / upscale.BINARY_NAME
        binary.write_text("#!/bin/sh\n")
        name, found = upscale.resolve_engine("auto", tmp_path)
        assert name == "realesrgan" and found == binary.resolve()

    def test_pillow_stays_pillow_even_when_binary_exists(self, tmp_path):
        (tmp_path / upscale.BINARY_NAME).write_text("#!/bin/sh\n")
        assert upscale.resolve_engine("pillow", tmp_path)[0] == "pillow"


class TestLoad:
    def test_applies_crop(self, tmp_path, photo):
        p = tmp_path / "a.jpg"
        photo(100, 200).save(p)
        assert upscale.load(p, (10, 20, 60, 120)).size == (50, 100)

    def test_no_crop_returns_full_image(self, tmp_path, photo):
        p = tmp_path / "a.jpg"
        photo(100, 200).save(p)
        assert upscale.load(p).size == (100, 200)

    def test_converts_to_rgb(self, tmp_path):
        p = tmp_path / "g.jpg"
        Image.new("L", (40, 40), 128).save(p)
        assert upscale.load(p).mode == "RGB"


class TestParseSize:
    def test_parses(self):
        assert upscale.parse_size("1920x1080") == (1920, 1080)

    def test_case_insensitive(self):
        assert upscale.parse_size("1920X1080") == (1920, 1080)

    @pytest.mark.parametrize("bad", ["1920", "axb", "", "1920*1080"])
    def test_rejects_garbage(self, bad):
        with pytest.raises(argparse.ArgumentTypeError):
            upscale.parse_size(bad)
