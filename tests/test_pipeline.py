"""The parts a mutation test showed were unguarded.

Replacing process() with a bare resize -- deleting both the Real-ESRGAN
dispatch and the unsharp mask -- used to pass the whole suite. So did
disabling the max_aspect guard. These tests exist so that stops being true,
and so the pipeline is exercised end to end at least once.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest
from PIL import Image

import crop_editor  # imported for coverage; it had none at all
import detect_crops
import extract_email
import photos
import review
import setup_realesrgan
import upscale


class TestProcess:
    def test_applies_the_unsharp_mask(self, photo):
        # The README devotes a paragraph to threshold=3 sharpening. Without
        # it, output is a plain Lanczos resample.
        src = photo(100, 80, seed=7)
        sharpened = upscale.process(src, (300, 240), "pillow", None)
        plain = src.resize((300, 240), Image.LANCZOS)
        assert sharpened.tobytes() != plain.tobytes(), "unsharp mask not applied"

    def test_hits_the_requested_size(self, photo):
        out = upscale.process(photo(100, 80), (300, 240), "pillow", None)
        assert out.size == (300, 240)

    def test_pillow_engine_never_shells_out(self, photo, monkeypatch):
        def explode(*a, **kw):
            raise AssertionError("pillow engine must not run a subprocess")

        monkeypatch.setattr(subprocess, "run", explode)
        upscale.process(photo(60, 40), (120, 80), "pillow", None)

    def test_realesrgan_is_skipped_when_not_enlarging(self, photo, monkeypatch):
        # Running a 4x model to then throw the pixels away is pure waste.
        monkeypatch.setattr(
            upscale, "esrgan_upscale",
            lambda *a: pytest.fail("should not upscale when shrinking"),
        )
        upscale.process(photo(400, 300), (200, 150), "realesrgan", None)

    def test_realesrgan_is_used_when_enlarging(self, photo, monkeypatch):
        called = []

        def fake(im, binary):
            called.append(binary)
            return im.resize((im.width * 4, im.height * 4), Image.LANCZOS)

        monkeypatch.setattr(upscale, "esrgan_upscale", fake)
        out = upscale.process(photo(50, 40), (200, 160), "realesrgan", "BIN")
        assert called == ["BIN"] and out.size == (200, 160)


class TestVerifyWritten:
    def test_accepts_a_correctly_framed_file(self, tmp_path, photo):
        src = photo(400, 300)
        framed = upscale.frame(src.resize((1440, 1080)), (1920, 1080), "black")
        p = tmp_path / "ok.jpg"
        framed.save(p, quality=95)
        assert upscale.verify_written(p, (400, 300), "black", (1920, 1080)) is None

    def test_catches_a_stretched_photo(self, tmp_path, photo):
        # A real regression this must catch: width and height scaled
        # independently. The previous check could not detect this because
        # it never looked at the file.
        stretched = photo(400, 300).resize((1920, 1080))
        p = tmp_path / "bad.jpg"
        upscale.frame(stretched, (1920, 1080), "black").save(p, quality=95)
        assert upscale.verify_written(p, (400, 300), "black", (1920, 1080))

    def test_catches_a_wrong_canvas(self, tmp_path, photo):
        p = tmp_path / "small.jpg"
        photo(640, 480).save(p, quality=95)
        assert upscale.verify_written(p, (400, 300), "black", (1920, 1080))

    def test_tolerates_dark_photo_edges(self, tmp_path, photo):
        # A photo whose own outer rows are dark measures a few pixels
        # smaller than it is; that is measurement slop, not drift.
        # One dark row each end, which at 4x is the ~8px shortfall seen on
        # a real frame (planned 840x868, measured 840x860).
        src = photo(210, 217)
        src.paste(Image.new("RGB", (210, 1), (2, 2, 2)), (0, 0))
        src.paste(Image.new("RGB", (210, 1), (2, 2, 2)), (0, 216))
        p = tmp_path / "darkedge.jpg"
        upscale.frame(src.resize((840, 868)), (1920, 1080), "black").save(
            p, quality=95
        )
        assert upscale.verify_written(p, (210, 217), "black", (1920, 1080)) is None

    def test_unpadded_mode_checks_the_whole_file(self, tmp_path, photo):
        p = tmp_path / "n.jpg"
        photo(400, 300).resize((800, 600)).save(p, quality=95)
        assert upscale.verify_written(p, (400, 300), "none", (1920, 1080)) is None


class TestValidateCrop:
    def test_accepts_a_sane_rect(self):
        assert upscale.validate_crop([10, 20, 60, 80], (100, 100), "a") == (
            10, 20, 60, 80
        )

    @pytest.mark.parametrize("bad", [
        [0, 0, 500, 500],      # outside the image: Pillow would pad with black
        [80, 60, 10, 10],      # reversed
        [0, 0, 0, 10],         # empty
        [-5, 0, 10, 10],       # negative
        [0, 0, 10],            # too few
        "nonsense",
        [0, 0, 10.5, 10],      # not integers
        [True, 0, 10, 10],     # bools are not coordinates
    ])
    def test_rejects_bad_rects(self, bad):
        with pytest.raises(ValueError, match="pic.jpg"):
            upscale.validate_crop(bad, (100, 80), "pic.jpg")

    def test_out_of_bounds_does_not_reach_pillow(self, tmp_path, photo):
        p = tmp_path / "a.jpg"
        photo(100, 80).save(p)
        with pytest.raises(ValueError):
            upscale.load(p, (0, 0, 500, 500))


class TestFrameInvariant:
    def test_refuses_to_crop_an_oversized_photo(self):
        # "Framing pads, it never crops" is a documented invariant.
        big = Image.new("RGB", (2000, 1200))
        with pytest.raises(ValueError, match="exceeds"):
            upscale.frame(big, (1920, 1080), "black")


class TestReviewHtml:
    def test_escapes_filenames(self):
        row = {
            "name": 'a" onerror=alert(1) x="<script>.jpg',
            "src_w": 1, "src_h": 1, "out_w": 2, "out_h": 2,
            "scale": 2.0, "cropped": False,
        }
        out = review.build([row], "originals", "output")
        # The payload may survive as inert text; what must not happen is
        # breaking out of the src attribute or opening a real tag.
        assert '" onerror' not in out, "attribute quote not escaped"
        assert "<script>" not in out, "angle brackets not escaped"
        assert "&quot;" in out and "&lt;script&gt;" in out

    def test_renders_one_card_per_row(self):
        rows = [
            {"name": f"{i}.jpg", "src_w": 1, "src_h": 1, "out_w": 2,
             "out_h": 2, "scale": 2.0, "cropped": False}
            for i in range(3)
        ]
        assert review.build(rows, "originals", "output").count("<figure>") == 3


class TestImageDiscovery:
    def test_finds_every_supported_extension(self, tmp_path, photo):
        # The bug: glob("*.jpg") silently skipped these, so a photo could be
        # extracted, reported as kept, then vanish from every later stage.
        for name in ("a.jpg", "b.JPG", "c.jpeg", "d.JPEG", "e.png"):
            photo(40, 30).save(tmp_path / name)
        assert len(photos.iter_images(tmp_path)) == 5

    def test_skips_subdirectories(self, tmp_path, photo):
        photo(40, 30).save(tmp_path / "a.jpg")
        (tmp_path / "_excluded").mkdir()
        photo(40, 30).save(tmp_path / "_excluded" / "b.jpg")
        assert [p.name for p in photos.iter_images(tmp_path)] == ["a.jpg"]

    def test_unique_path_avoids_collisions(self, tmp_path):
        (tmp_path / "a.jpg").write_bytes(b"x")
        assert photos.unique_path(tmp_path, "a.jpg").name == "a-2.jpg"


class TestEndToEnd:
    """One real run of every stage over synthetic images."""

    def test_full_pipeline(self, tmp_path, photo, monkeypatch):
        originals = tmp_path / "originals"
        originals.mkdir()
        # A letterboxed "screenshot" and a plain photo.
        shot = Image.new("RGB", (296, 640), (0, 0, 0))
        shot.paste(photo(296, 300, seed=3), (0, 170))
        shot.save(originals / "shot.jpg", quality=95)
        photo(400, 300, seed=4).save(originals / "plain.jpg", quality=95)

        monkeypatch.chdir(tmp_path)
        crops, html_out = tmp_path / "crops.json", tmp_path / "crops.html"
        assert detect_crops.main([
            "-i", str(originals), "-j", str(crops), "--html", str(html_out)
        ]) == 0
        assert json.loads(crops.read_text()).keys() == {"shot.jpg", "plain.jpg"}

        out_dir, rev = tmp_path / "output", tmp_path / "review.html"
        assert upscale.main([
            "-i", str(originals), "-o", str(out_dir), "-c", str(crops),
            "--engine", "pillow", "--review", str(rev),
        ]) == 0, "pipeline reported aspect ratio drift"

        written = sorted(out_dir.glob("*.jpg"))
        assert len(written) == 2
        assert all(Image.open(f).size == (1920, 1080) for f in written)
        assert rev.exists() and html_out.exists()

    def test_dry_run_writes_nothing(self, tmp_path, photo, monkeypatch):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "a.jpg")
        monkeypatch.chdir(tmp_path)
        out_dir = tmp_path / "output"
        assert upscale.main([
            "-i", str(originals), "-o", str(out_dir), "--dry-run"
        ]) == 0
        assert not out_dir.exists()


class TestCliContract:
    """CLAUDE.md specifies main(argv=None) returning an exit code."""

    @pytest.mark.parametrize("mod", [
        extract_email, detect_crops, upscale, crop_editor, setup_realesrgan,
    ])
    def test_main_accepts_argv(self, mod):
        import inspect
        assert "argv" in inspect.signature(mod.main).parameters

    @pytest.mark.parametrize("mod", [extract_email, detect_crops, upscale])
    def test_help_exits_zero(self, mod, capsys):
        # Actually runs main, rather than only inspecting its signature.
        with pytest.raises(SystemExit) as e:
            mod.main(["--help"])
        assert e.value.code == 0
        assert "usage" in capsys.readouterr().out.lower()

    def test_extractor_imports_nothing_from_pillow(self):
        # It must run on macOS system Python before the venv exists.
        # Parsing the source catches `import PIL` and `from PIL import X`
        # alike; the old version only caught one spelling of one of them.
        import ast
        tree = ast.parse(pathlib.Path(extract_email.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(a.name.split(".")[0] == "PIL" for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "PIL"

    def test_extractor_runs_without_pillow(self, tmp_path, monkeypatch):
        # Belt and braces: hide PIL entirely and re-import the module.
        import importlib
        import sys
        monkeypatch.setitem(sys.modules, "PIL", None)
        for name in [m for m in sys.modules if m.startswith("PIL")]:
            monkeypatch.delitem(sys.modules, name, raising=False)
        mod = importlib.reload(extract_email)
        assert mod.jpeg_dimensions(b"") is None
