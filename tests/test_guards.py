"""Tests for guards that a mutation pass showed were entirely uncovered.

A review deleted each of the following and ran the suite green: the crop
editor's token check and its path scoping, the installer's checksum
verification and archive-escape guard, EXIF orientation handling, the
non-zero exit on drift, --quality, the crops.json backup, the image sort
order, shave_solid_edges in its entirety, and the unsharp mask parameters
the README describes as load-bearing.

Every test here exists to kill one of those mutations. If you weaken a
guard, something in this file must go red.
"""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer

import pytest
from PIL import Image, ImageFilter

import crop_editor
import detect_crops
import extract_email
import photos
import setup_realesrgan
import upscale

# --------------------------------------------------------------------------
# the unsharp mask the README devotes a paragraph to


class TestUnsharpParameters:
    def test_output_matches_the_declared_parameters_exactly(self, photo):
        # Pins radius/percent/threshold. The previous test only asserted
        # "some filter ran", so threshold=0 -- the exact failure the source
        # comment warns about -- passed happily.
        src = photo(90, 70, seed=11)
        got = upscale.process(src, (270, 210), "pillow", None)
        want = src.resize((270, 210), Image.LANCZOS).filter(
            ImageFilter.UnsharpMask(radius=1.5, percent=70, threshold=3)
        )
        assert got.tobytes() == want.tobytes()

    def test_threshold_is_not_zero(self, photo):
        # threshold=3 is what stops JPEG blocking in flat sky being
        # amplified; zero would sharpen every flat region.
        src = photo(90, 70, seed=12)
        got = upscale.process(src, (270, 210), "pillow", None)
        zeroed = src.resize((270, 210), Image.LANCZOS).filter(
            ImageFilter.UnsharpMask(radius=1.5, percent=70, threshold=0)
        )
        assert got.tobytes() != zeroed.tobytes()


# --------------------------------------------------------------------------
# EXIF orientation


class TestExifOrientation:
    def test_rotates_a_sideways_photo(self, tmp_path, photo):
        # Orientation 6 means "rotate 90 CW to display". Dropping
        # exif_transpose silently serves portrait photos on their side.
        src = photo(100, 60, seed=5)
        exif = Image.Exif()
        exif[274] = 6
        p = tmp_path / "rot.jpg"
        src.save(p, exif=exif)
        assert upscale.load(p).size == (60, 100)

    def test_leaves_an_upright_photo_alone(self, tmp_path, photo):
        p = tmp_path / "up.jpg"
        photo(100, 60).save(p)
        assert upscale.load(p).size == (100, 60)


# --------------------------------------------------------------------------
# crop editor: path scoping, token, Host


@pytest.fixture
def editor(tmp_path, photo):
    """A running crop editor bound to an ephemeral port."""
    images = tmp_path / "originals"
    images.mkdir()
    photo(40, 30).save(images / "a.jpg")
    (tmp_path / "secret.eml").write_text("private mail")
    crops = tmp_path / "crops.json"
    crops.write_text(json.dumps({"a.jpg": None}))

    token = "test-token"
    handler = crop_editor.make_handler(images.resolve(), crops, "<page>", token)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", crops, token
    srv.shutdown()


def fetch(url, method="GET", body=None, headers=None):
    req = urllib.request.Request(
        url, data=body, method=method, headers=headers or {}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class TestCropEditorServing:
    def test_serves_images_under_img(self, editor):
        base, _, _ = editor
        assert fetch(f"{base}/img/a.jpg")[0] == 200

    def test_refuses_anything_outside_img(self, editor):
        base, _, _ = editor
        # /a.jpg is the telling one: the image directory is the server root,
        # so without the /img/ gate this path would resolve and 200.
        for path in ("/a.jpg", "/crops.json", "/favicon.ico", "/photos.py"):
            assert fetch(f"{base}{path}")[0] == 404, f"{path} was served"

    def test_favicon_does_not_raise(self, editor):
        # A NUL-byte path trick used to escape as an uncaught ValueError,
        # so every browser's unprompted favicon request printed a traceback
        # and killed the connection.
        assert fetch(f"{editor[0]}/favicon.ico")[0] == 404

    def test_blocks_traversal_out_of_the_image_directory(self, editor):
        base, _, _ = editor
        status, _ = fetch(f"{base}/img/../../secret.eml")
        assert status == 404


class TestCropEditorWrites:
    def test_rejects_a_post_without_the_token(self, editor):
        base, crops, _ = editor
        before = crops.read_text()
        status, _ = fetch(
            f"{base}/crops.json", "POST", b'{"a.jpg": [1,2,3,4]}',
            {"Content-Type": "application/json"},
        )
        assert status == 403
        assert crops.read_text() == before, "crops.json was overwritten"

    def test_rejects_a_wrong_token(self, editor):
        base, crops, _ = editor
        status, _ = fetch(
            f"{base}/crops.json", "POST", b"{}",
            {"Content-Type": "application/json", "X-Edit-Token": "nope"},
        )
        assert status == 403

    def test_accepts_the_right_token(self, editor):
        base, crops, token = editor
        status, _ = fetch(
            f"{base}/crops.json", "POST", b'{"a.jpg": [1, 2, 3, 4]}',
            {"Content-Type": "application/json", "X-Edit-Token": token},
        )
        assert status == 204
        assert json.loads(crops.read_text()) == {"a.jpg": [1, 2, 3, 4]}

    def test_rejects_a_foreign_host_header(self, editor):
        # Loopback binding alone does not stop DNS rebinding.
        base, _, token = editor
        status, _ = fetch(f"{base}/", headers={"Host": "evil.example"})
        assert status == 403


# --------------------------------------------------------------------------
# installer: checksum and archive escape


def build_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


class TestInstallerSafety:
    def test_refuses_a_bad_checksum(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            setup_realesrgan, "download",
            lambda url, dest, quiet=False: dest.write_bytes(b"not the release"),
        )
        with pytest.raises(SystemExit, match="checksum mismatch"):
            setup_realesrgan.install(tmp_path / "tools", quiet=True)

    def test_installs_nothing_when_the_checksum_fails(self, tmp_path, monkeypatch):
        tools = tmp_path / "tools"
        monkeypatch.setattr(
            setup_realesrgan, "download",
            lambda url, dest, quiet=False: dest.write_bytes(b"wrong"),
        )
        with pytest.raises(SystemExit):
            setup_realesrgan.install(tools, quiet=True)
        assert not (tools / setup_realesrgan.BINARY).exists()

    def test_archive_members_cannot_escape_the_tools_directory(
        self, tmp_path, monkeypatch
    ):
        tools = tmp_path / "tools"
        payload = build_zip({
            setup_realesrgan.BINARY: b"#!/bin/sh\n",
            "models/x.param": b"m",
            "../../escaped.txt": b"should never be written",
        })
        monkeypatch.setattr(
            setup_realesrgan, "download",
            lambda url, dest, quiet=False: dest.write_bytes(payload),
        )
        monkeypatch.setattr(
            setup_realesrgan, "sha256", lambda p: setup_realesrgan.SHA256
        )
        setup_realesrgan.install(tools, quiet=True)
        for where in (tmp_path.parent, tmp_path, tools):
            assert not (where / "escaped.txt").exists(), f"escaped into {where}"
        assert (tools / setup_realesrgan.BINARY).exists()

    def test_reinstalls_when_models_are_missing(self, tmp_path, monkeypatch):
        # "already installed" must not be claimed for a half-unpacked tree.
        tools = tmp_path / "tools"
        tools.mkdir()
        (tools / setup_realesrgan.BINARY).write_text("#!/bin/sh\n")
        calls = []
        payload = build_zip({
            setup_realesrgan.BINARY: b"#!/bin/sh\n", "models/x.param": b"m",
        })

        def fake(url, dest, quiet=False):
            calls.append(url)
            dest.write_bytes(payload)

        monkeypatch.setattr(setup_realesrgan, "download", fake)
        monkeypatch.setattr(
            setup_realesrgan, "sha256", lambda p: setup_realesrgan.SHA256
        )
        setup_realesrgan.install(tools, quiet=True)
        assert calls, "did not re-download despite missing models"

    def test_skips_work_when_fully_installed(self, tmp_path, monkeypatch):
        tools = tmp_path / "tools"
        (tools / "models").mkdir(parents=True)
        (tools / setup_realesrgan.BINARY).write_text("#!/bin/sh\n")
        (tools / "models" / "x.param").write_text("m")
        monkeypatch.setattr(
            setup_realesrgan, "download",
            lambda *a, **k: pytest.fail("should not re-download"),
        )
        setup_realesrgan.install(tools, quiet=True)


# --------------------------------------------------------------------------
# odds and ends that mutation showed were free to break


class TestShaveSolidEdges:
    def test_removes_flat_black_edges(self, photo):
        im = Image.new("RGB", (100, 100), (0, 0, 0))
        im.paste(photo(60, 60, seed=9), (20, 20))
        px = list(im.convert("L").getdata())
        x0, y0, x1, y1 = detect_crops.shave_solid_edges(px, 100, (0, 0, 99, 99))
        assert (x0, y0) > (0, 0) and (x1, y1) < (99, 99)

    def test_leaves_photographic_edges_alone(self, photo):
        im = photo(80, 80, seed=10)
        px = list(im.convert("L").getdata())
        assert detect_crops.shave_solid_edges(px, 80, (0, 0, 79, 79)) == (
            0, 0, 79, 79
        )


class TestCropPersistence:
    def test_hand_edited_crops_survive_a_rerun(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "a.jpg")
        crops = tmp_path / "crops.json"
        args = ["-i", str(originals), "-j", str(crops),
                "--html", str(tmp_path / "c.html")]
        detect_crops.main(args)
        crops.write_text(json.dumps({"a.jpg": [1, 2, 100, 80]}))
        detect_crops.main(args)
        assert json.loads(crops.read_text())["a.jpg"] == [1, 2, 100, 80], (
            "re-running discarded a hand-made crop"
        )

    def test_redetect_overrides_them(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "a.jpg")
        crops = tmp_path / "crops.json"
        crops.write_text(json.dumps({"a.jpg": [1, 2, 100, 80]}))
        detect_crops.main(["-i", str(originals), "-j", str(crops),
                           "--html", str(tmp_path / "c.html"), "--redetect"])
        assert json.loads(crops.read_text())["a.jpg"] is None

    def test_previous_crops_are_backed_up(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "a.jpg")
        crops = tmp_path / "crops.json"
        args = ["-i", str(originals), "-j", str(crops),
                "--html", str(tmp_path / "c.html")]
        detect_crops.main(args)
        detect_crops.main(args)
        assert crops.with_suffix(".json.bak").exists()


class TestExitCodes:
    def test_nonzero_when_a_written_file_drifts(
        self, tmp_path, photo, monkeypatch
    ):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "a.jpg")
        monkeypatch.setattr(
            upscale, "verify_written", lambda *a: "pretend drift"
        )
        assert upscale.main([
            "-i", str(originals), "-o", str(tmp_path / "out"),
            "--review", str(tmp_path / "r.html"), "--engine", "pillow",
        ]) == 1

    def test_nonzero_when_a_file_cannot_be_read(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "good.jpg")
        (originals / "broken.jpg").write_bytes(b"\xff\xd8not a jpeg")
        review = tmp_path / "r.html"
        code = upscale.main([
            "-i", str(originals), "-o", str(tmp_path / "out"),
            "--review", str(review), "--engine", "pillow",
        ])
        assert code == 1
        # The good file must still be produced, and the review page written.
        assert (tmp_path / "out" / "good.jpg").exists()
        assert review.exists(), "one bad file skipped the whole review step"


class TestQualityIsHonoured:
    def test_lower_quality_makes_smaller_files(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300, seed=2).save(originals / "a.jpg")
        sizes = {}
        for q in (20, 95):
            out = tmp_path / f"out{q}"
            upscale.main([
                "-i", str(originals), "-o", str(out), "--quality", str(q),
                "--review", str(tmp_path / f"r{q}.html"), "--engine", "pillow",
            ])
            sizes[q] = (out / "a.jpg").stat().st_size
        assert sizes[20] < sizes[95]

    def test_rejects_an_out_of_range_quality(self):
        with pytest.raises(SystemExit):
            upscale.main(["--quality", "500"])

    def test_rejects_a_non_positive_max_scale(self):
        # --max-scale 0 produced a frame with a single visible pixel and
        # still reported "aspect ratio preserved".
        with pytest.raises(SystemExit):
            upscale.main(["--max-scale", "0"])


class TestOutputNaming:
    def test_same_stem_different_extensions_do_not_collide(self, tmp_path):
        taken: set[str] = set()
        from pathlib import Path
        names = [
            upscale.output_name(Path(n), taken)
            for n in ("a.jpg", "a.png", "a.jpeg")
        ]
        assert len(set(names)) == 3, f"outputs collided: {names}"

    def test_naming_is_stable_across_runs(self):
        from pathlib import Path
        srcs = [Path(n) for n in ("a.jpg", "a.png")]
        t1: set[str] = set()
        t2: set[str] = set()
        assert [upscale.output_name(p, t1) for p in srcs] == [
            upscale.output_name(p, t2) for p in srcs
        ]

    def test_pipeline_does_not_collide_colliding_stems(self, tmp_path, photo):
        # The unit test above covers output_name itself; this covers the
        # call site, which is where the bug actually lived.
        originals = tmp_path / "originals"
        originals.mkdir()
        for name, seed in (("a.jpg", 1), ("a.png", 2), ("a.jpeg", 3)):
            photo(120, 90, seed=seed).save(originals / name)
        out = tmp_path / "out"
        upscale.main([
            "-i", str(originals), "-o", str(out), "--engine", "pillow",
            "--review", str(tmp_path / "r.html"),
        ])
        assert len(list(out.glob("*.jpg"))) == 3, "outputs overwrote each other"

    def test_discovery_order_is_exact(self, tmp_path, photo):
        for n in ("b.jpg", "a.png", "a.jpg", "aa.jpg"):
            photo(20, 20).save(tmp_path / n)
        assert [p.name for p in photos.iter_images(tmp_path)] == [
            "a.jpg", "a.png", "b.jpg", "aa.jpg",
        ]

    def test_discovery_order_is_deterministic(self, tmp_path, photo):
        for n in ("a.png", "a.jpg", "a.jpeg"):
            photo(20, 20).save(tmp_path / n)
        once = [p.name for p in photos.iter_images(tmp_path)]
        assert once == sorted(once, key=lambda n: (len(n.split(".")[0]),
                                                   n.split(".")[0], n.split(".")[-1]))
        assert once == [p.name for p in photos.iter_images(tmp_path)]


class TestNeverOverwritesTheOriginals:
    """The one unrecoverable mistake this tool could make."""

    def test_refuses_output_equal_to_input(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "only_copy.jpg")
        before = (originals / "only_copy.jpg").read_bytes()
        with pytest.raises(SystemExit, match="refusing to write"):
            upscale.main([
                "-i", str(originals), "-o", str(originals),
                "--engine", "pillow", "--review", str(tmp_path / "r.html"),
            ])
        assert (originals / "only_copy.jpg").read_bytes() == before

    def test_refuses_even_when_spelled_differently(self, tmp_path, photo):
        # ./originals and originals/ and originals/../originals are the
        # same directory; the guard resolves before comparing.
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "a.jpg")
        with pytest.raises(SystemExit, match="refusing to write"):
            upscale.main([
                "-i", str(originals), "-o", str(originals / ".." / "originals"),
                "--engine", "pillow", "--review", str(tmp_path / "r.html"),
            ])

    def test_refuses_a_case_differing_path_on_a_case_insensitive_fs(
        self, tmp_path, photo
    ):
        # macOS ships case-insensitive APFS, so ORIGINALS and originals are
        # one directory. resolve() == resolve() compares strings and misses
        # it, which let -o ORIGINALS destroy every source photo.
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "only_copy.jpg")
        before = (originals / "only_copy.jpg").read_bytes()
        shouty = tmp_path / "ORIGINALS"
        if not shouty.exists():
            pytest.skip("filesystem is case-sensitive; guard not exercised")
        with pytest.raises(SystemExit, match="refusing to write"):
            upscale.main([
                "-i", str(originals), "-o", str(shouty),
                "--engine", "pillow", "--review", str(tmp_path / "r.html"),
            ])
        assert (originals / "only_copy.jpg").read_bytes() == before

    def test_same_directory_detects_case_and_symlinks(self, tmp_path):
        import os
        real = tmp_path / "originals"
        real.mkdir()
        link = tmp_path / "link"
        os.symlink(real, link)
        assert photos.same_directory(real, link)
        assert photos.same_directory(real, tmp_path / "originals" / ".." / "originals")
        assert not photos.same_directory(real, tmp_path)

    def test_a_different_directory_is_fine(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "a.jpg")
        assert upscale.main([
            "-i", str(originals), "-o", str(tmp_path / "out"),
            "--engine", "pillow", "--review", str(tmp_path / "r.html"),
        ]) == 0


class TestUnreadableFileKeepsItsCrop:
    def test_hand_made_crop_survives_an_unreadable_file(self, tmp_path, photo):
        import json as _json
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "good.jpg")
        (originals / "bad.jpg").write_bytes(b"\xff\xd8not a jpeg")
        crops = tmp_path / "crops.json"
        crops.write_text(_json.dumps({"bad.jpg": [10, 10, 100, 100]}))
        detect_crops.main([
            "-i", str(originals), "-j", str(crops),
            "--html", str(tmp_path / "c.html"),
        ])
        assert _json.loads(crops.read_text()).get("bad.jpg") == [10, 10, 100, 100]


class TestCropCoordinateSpace:
    """detect_crops measures, upscale.load crops -- in the same space."""

    @pytest.mark.parametrize("orientation", [1, 2, 3, 4, 6, 8])
    def test_detect_and_load_agree_on_dimensions(
        self, tmp_path, photo, orientation
    ):
        # For orientation 3 the dimensions are unchanged, so no bounds
        # check can catch a mismatch -- the crop just lands on the wrong
        # part of the photo. The spaces have to agree by construction.
        src = photo(160, 100, seed=4)
        exif = Image.Exif()
        exif[274] = orientation
        p = tmp_path / "rot.jpg"
        src.save(p, exif=exif)

        from PIL import ImageOps
        with Image.open(p) as opened:
            measured = ImageOps.exif_transpose(opened).size
        assert upscale.load(p).size == measured

    def test_a_crop_lands_on_the_region_it_was_drawn_over(self, tmp_path):
        # Mark the top-left quadrant red, save it rotated 180, then crop
        # the top-left as the editor would report it. Must come back red.
        im = Image.new("RGB", (160, 100), (0, 0, 255))
        im.paste(Image.new("RGB", (80, 50), (255, 0, 0)), (0, 0))
        exif = Image.Exif()
        exif[274] = 3
        p = tmp_path / "flipped.jpg"
        im.transpose(Image.ROTATE_180).save(p, exif=exif)

        got = upscale.load(p, (0, 0, 80, 50)).resize((1, 1)).getpixel((0, 0))
        assert got[0] > 180 and got[2] < 80, f"crop landed elsewhere: {got}"


class TestUnsupportedFormats:
    def test_heic_is_set_aside_not_silently_dropped(self, tmp_path):
        # The failure: written to originals/, counted as kept, then
        # invisible to every later stage because photos.SUFFIXES has no
        # .heic. HEIC is what an iPhone produces by default.
        assert extract_email.is_excluded("IMG_1.HEIC", (4032, 3024)) is not None
        assert "convert" in extract_email.is_excluded("IMG_1.HEIC", None)

    @pytest.mark.parametrize("name", [
        "a.heic", "a.HEIC", "a.avif", "a.tiff_but_not", "noextension",
    ])
    def test_anything_the_pipeline_cannot_see_is_excluded(self, name):
        from pathlib import Path as _P
        if _P(name).suffix.lower() in photos.SUFFIXES:
            pytest.skip("supported")
        assert extract_email.is_excluded(name, (4000, 3000)) is not None

    def test_supported_formats_still_pass(self):
        for name in ("a.jpg", "b.JPEG", "c.png", "d.webp"):
            assert extract_email.is_excluded(name, (4000, 3000)) is None

    def test_everything_kept_is_visible_to_the_pipeline(self, tmp_path, photo):
        # The invariant: anything extract_email counts as kept must be
        # found by photos.iter_images.
        out = tmp_path / "originals"
        out.mkdir()
        for name in ("a.jpg", "b.PNG", "c.heic", "d.avif"):
            (out / name).write_bytes(b"x")
        kept = [n for n in ("a.jpg", "b.PNG", "c.heic", "d.avif")
                if extract_email.is_excluded(n, (4000, 3000)) is None]
        visible = {p.name for p in photos.iter_images(out)}
        assert set(kept) <= visible, f"kept but invisible: {set(kept) - visible}"

    def test_zero_height_does_not_divide_by_zero(self, tmp_path, capsys):
        rows = [("weird.jpg", (400, 0), False, None)]
        extract_email.print_manifest(rows, "m.eml", tmp_path, tmp_path)
        assert "weird.jpg" in capsys.readouterr().out


class TestCropsFileShape:
    """crops.json is hand-editable, so all three consumers must survive it."""

    def test_rejects_a_non_object_crops_file(self, tmp_path):
        bad = tmp_path / "crops.json"
        bad.write_text("[1, 2, 3]")
        with pytest.raises(ValueError, match="expected an object"):
            photos.load_crops(bad)

    def test_rejects_malformed_json(self, tmp_path):
        bad = tmp_path / "crops.json"
        bad.write_text("{not json")
        with pytest.raises(ValueError, match="not valid JSON"):
            photos.load_crops(bad)

    def test_rejects_a_bad_crop_value(self, tmp_path):
        bad = tmp_path / "crops.json"
        bad.write_text('{"a.jpg": "whoops"}')
        with pytest.raises(ValueError, match="a.jpg"):
            photos.load_crops(bad)

    @pytest.mark.parametrize("mod", ["detect_crops", "upscale", "crop_editor"])
    def test_every_consumer_rejects_it_cleanly(self, tmp_path, photo, mod):
        # The validation was written once and two consumers kept a bare
        # json.loads, so the same file crashed with JSONDecodeError in one
        # and AttributeError in another.
        import importlib
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(100, 80).save(originals / "a.jpg")
        bad = tmp_path / "crops.json"
        bad.write_text("[1, 2, 3]")
        m = importlib.import_module(mod)
        with pytest.raises(SystemExit):
            m.main([
                "-i", str(originals), "-j" if mod != "upscale" else "-c",
                str(bad), "-o", str(tmp_path / "out"),
            ] if mod == "upscale" else [
                "-i", str(originals), "-j", str(bad),
                "--html", str(tmp_path / "c.html"),
            ])

    def test_missing_file_is_fine(self, tmp_path):
        assert photos.load_crops(tmp_path / "nope.json") == {}
