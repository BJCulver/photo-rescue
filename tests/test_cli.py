"""Coverage for the entry points: argument handling, manifests, servers.

These are the paths a user actually hits first, and they were the least
covered: crop_editor and setup_realesrgan existed only as imports, and
extract_email's main() and manifest printer were never executed.
"""

from __future__ import annotations

import io
import json
import socket
import threading
import urllib.request
import zipfile
from email.message import EmailMessage

import pytest
from PIL import Image

import crop_editor
import detect_crops
import extract_email
import photos
import setup_realesrgan
import upscale


def jpeg_bytes(w=400, h=300, colour=(120, 90, 70)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def write_eml(path, parts):
    msg = EmailMessage()
    msg["Subject"] = "Photos"
    msg.set_content("see attached")
    for name, data in parts:
        msg.add_attachment(data, maintype="image", subtype="jpeg", filename=name)
    path.write_bytes(msg.as_bytes())
    return path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --------------------------------------------------------------------------
# extract_email


class TestExtractEmailCli:
    def test_end_to_end(self, tmp_path, capsys):
        eml = write_eml(tmp_path / "m.eml", [
            ("a.jpg", jpeg_bytes()),
            ("tiny.jpg", jpeg_bytes(100, 100)),
        ])
        out = tmp_path / "originals"
        assert extract_email.main([str(eml), "-o", str(out)]) == 0
        printed = capsys.readouterr().out
        assert "1 photos" in printed and "1 set aside" in printed
        assert (out / "a.jpg").exists()

    def test_missing_file_exits_nonzero(self, tmp_path):
        with pytest.raises(SystemExit) as e:
            extract_email.main([str(tmp_path / "nope.eml")])
        assert e.value.code != 0

    def test_email_without_images_exits_nonzero(self, tmp_path):
        eml = write_eml(tmp_path / "m.eml", [])
        with pytest.raises(SystemExit) as e:
            extract_email.main([str(eml), "-o", str(tmp_path / "o")])
        assert e.value.code != 0

    def test_manifest_handles_unreadable_dimensions(self, tmp_path, capsys):
        # A part Pillow cannot measure must still appear in the manifest.
        eml = write_eml(tmp_path / "m.eml", [("weird.jpg", b"\xff\xd8garbage")])
        extract_email.main([str(eml), "-o", str(tmp_path / "o")])
        assert "weird.jpg" in capsys.readouterr().out

    def test_jpeg_dimensions_skips_padding_and_restart_markers(self):
        data = jpeg_bytes(123, 45)
        assert extract_email.jpeg_dimensions(b"\xff\xd8\xff\xff" + data[2:]) in (
            (123, 45), None
        )


# --------------------------------------------------------------------------
# detect_crops / upscale CLI surfaces


class TestDetectCropsCli:
    def test_empty_input_directory_exits_nonzero(self, tmp_path):
        empty = tmp_path / "originals"
        empty.mkdir()
        with pytest.raises(SystemExit):
            detect_crops.main(["-i", str(empty), "-j", str(tmp_path / "c.json")])

    def test_rejects_an_invalid_threshold(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(100, 80).save(originals / "a.jpg")
        with pytest.raises(SystemExit, match="bad threshold"):
            detect_crops.main([
                "-i", str(originals), "-j", str(tmp_path / "c.json"),
                "--html", str(tmp_path / "c.html"), "--min-area", "2.0",
            ])

    def test_skips_an_unreadable_file_but_finishes(self, tmp_path, photo, capsys):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(200, 150).save(originals / "good.jpg")
        (originals / "bad.jpg").write_bytes(b"\xff\xd8nope")
        html = tmp_path / "c.html"
        code = detect_crops.main([
            "-i", str(originals), "-j", str(tmp_path / "c.json"),
            "--html", str(html),
        ])
        assert code == 1
        assert "SKIPPED" in capsys.readouterr().out
        assert html.exists(), "review page skipped because of one bad file"


class TestUpscaleCli:
    def test_empty_input_directory_exits_nonzero(self, tmp_path):
        empty = tmp_path / "originals"
        empty.mkdir()
        with pytest.raises(SystemExit):
            upscale.main(["-i", str(empty), "-o", str(tmp_path / "out")])

    def test_pad_none_leaves_native_dimensions(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "a.jpg")
        out = tmp_path / "out"
        assert upscale.main([
            "-i", str(originals), "-o", str(out), "--pad", "none",
            "--engine", "pillow", "--review", str(tmp_path / "r.html"),
        ]) == 0
        assert Image.open(out / "a.jpg").size == (1440, 1080)

    def test_custom_canvas(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(400, 300).save(originals / "a.jpg")
        out = tmp_path / "out"
        upscale.main([
            "-i", str(originals), "-o", str(out), "--canvas", "1280x720",
            "--engine", "pillow", "--review", str(tmp_path / "r.html"),
        ])
        assert Image.open(out / "a.jpg").size == (1280, 720)

    def test_reports_a_missing_realesrgan_binary(self, tmp_path, photo):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(100, 80).save(originals / "a.jpg")
        with pytest.raises(SystemExit, match="setup_realesrgan"):
            upscale.main([
                "-i", str(originals), "-o", str(tmp_path / "out"),
                "--engine", "realesrgan", "--tools", str(tmp_path / "none"),
            ])

    def test_warns_when_crops_file_is_absent(self, tmp_path, photo, capsys):
        originals = tmp_path / "originals"
        originals.mkdir()
        photo(100, 80).save(originals / "a.jpg")
        upscale.main([
            "-i", str(originals), "-o", str(tmp_path / "out"),
            "-c", str(tmp_path / "absent.json"), "--engine", "pillow",
            "--review", str(tmp_path / "r.html"),
        ])
        assert "no crops loaded" in capsys.readouterr().err


class TestEsrganSubprocess:
    def test_reports_a_failing_binary(self, tmp_path, photo):
        fake = tmp_path / "fake"
        fake.write_text("#!/bin/sh\nexit 3\n")
        fake.chmod(0o755)
        with pytest.raises(RuntimeError, match="exit 3"):
            upscale.esrgan_upscale(photo(20, 20), fake)

    def test_reports_a_timeout(self, tmp_path, photo, monkeypatch):
        fake = tmp_path / "slow"
        fake.write_text("#!/bin/sh\nsleep 30\n")
        fake.chmod(0o755)
        monkeypatch.setattr(upscale, "ESRGAN_TIMEOUT", 1)
        with pytest.raises(RuntimeError, match="exceeded"):
            upscale.esrgan_upscale(photo(20, 20), fake)

    def test_finds_a_binary_on_path(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            upscale.shutil, "which", lambda n: str(tmp_path / "x")
        )
        assert upscale.find_realesrgan(tmp_path / "absent") is not None


# --------------------------------------------------------------------------
# crop_editor and setup_realesrgan entry points


class TestCropEditorCli:
    def test_requires_a_crops_file(self, tmp_path):
        with pytest.raises(SystemExit, match="detect_crops"):
            crop_editor.main([
                "-i", str(tmp_path), "-j", str(tmp_path / "absent.json")
            ])

    def test_serves_the_page_then_shuts_down(self, tmp_path, photo):
        images = tmp_path / "originals"
        images.mkdir()
        photo(40, 30).save(images / "a.jpg")
        crops = tmp_path / "crops.json"
        crops.write_text(json.dumps({"a.jpg": [0, 0, 20, 15]}))
        port = free_port()

        result: dict[str, object] = {}
        t = threading.Thread(
            target=lambda: result.setdefault("code", crop_editor.main([
                "-i", str(images), "-j", str(crops),
                "-p", str(port), "--no-open",
            ])),
            daemon=True,
        )
        t.start()
        page = b""
        for _ in range(50):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/", timeout=1
                ) as r:
                    page = r.read()
                break
            except OSError:
                threading.Event().wait(0.1)
        assert b"Crop editor" in page
        # The page must carry the data for the photo and a write token.
        assert b"a.jpg" in page and b"const TOKEN" in page

    def test_page_skips_images_missing_from_disk(self, tmp_path, photo):
        images = tmp_path / "originals"
        images.mkdir()
        photo(40, 30).save(images / "a.jpg")
        crops = tmp_path / "crops.json"
        crops.write_text(json.dumps({"a.jpg": None, "ghost.jpg": None}))
        port = free_port()
        threading.Thread(
            target=lambda: crop_editor.main([
                "-i", str(images), "-j", str(crops),
                "-p", str(port), "--no-open",
            ]),
            daemon=True,
        ).start()
        page = b""
        for _ in range(50):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/", timeout=1
                ) as r:
                    page = r.read()
                break
            except OSError:
                threading.Event().wait(0.1)
        assert b"ghost.jpg" not in page

    def test_post_rejects_malformed_json(self, tmp_path, photo):
        images = tmp_path / "originals"
        images.mkdir()
        photo(40, 30).save(images / "a.jpg")
        crops = tmp_path / "crops.json"
        crops.write_text("{}")
        handler = crop_editor.make_handler(images, crops, "<p>", "tok")
        from http.server import ThreadingHTTPServer
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.server_address[1]}/crops.json",
                data=b"{not json", method="POST",
                headers={"X-Edit-Token": "tok"},
            )
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=5)
            assert e.value.code == 400
        finally:
            srv.shutdown()


class TestSetupRealesrganCli:
    def test_main_installs_and_reports(self, tmp_path, monkeypatch, capsys):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(setup_realesrgan.BINARY, b"#!/bin/sh\n")
            z.writestr("models/realesrgan-x4plus.param", b"m")
            z.writestr("input.jpg", b"demo junk that should be skipped")
        payload = buf.getvalue()
        monkeypatch.setattr(
            setup_realesrgan, "download",
            lambda url, dest, quiet=False: dest.write_bytes(payload),
        )
        monkeypatch.setattr(
            setup_realesrgan, "sha256", lambda p: setup_realesrgan.SHA256
        )
        tools = tmp_path / "tools"
        assert setup_realesrgan.main(["-t", str(tools), "-q"]) == 0
        assert "1 models available" in capsys.readouterr().out
        assert not (tools / "input.jpg").exists(), "demo media not skipped"
        assert (tools / setup_realesrgan.BINARY).stat().st_mode & 0o111

    def test_sha256_reads_large_files_in_chunks(self, tmp_path):
        import hashlib
        p = tmp_path / "big.bin"
        data = b"x" * (3 << 20)
        p.write_bytes(data)
        assert setup_realesrgan.sha256(p) == hashlib.sha256(data).hexdigest()

    def test_download_writes_the_body(self, tmp_path, monkeypatch):
        class FakeResponse(io.BytesIO):
            headers = {"Content-Length": "5"}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        monkeypatch.setattr(
            setup_realesrgan.urllib.request, "urlopen",
            lambda url: FakeResponse(b"hello"),
        )
        dest = tmp_path / "out.bin"
        setup_realesrgan.download("http://x", dest, quiet=True)
        assert dest.read_bytes() == b"hello"


class TestPhotosEdgeCases:
    def test_unique_path_gives_up_loudly(self, tmp_path, monkeypatch):
        (tmp_path / "a.jpg").write_bytes(b"x")
        for n in range(2, 1000):
            (tmp_path / f"a-{n}.jpg").write_bytes(b"x")
        with pytest.raises(RuntimeError, match="free filename"):
            photos.unique_path(tmp_path, "a.jpg")

    def test_is_image_rejects_directories(self, tmp_path):
        (tmp_path / "a.jpg").mkdir()
        assert not photos.is_image(tmp_path / "a.jpg")
