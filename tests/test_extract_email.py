"""Email extraction: MIME walking, filename decoding, dedup, exclusions."""

from email.message import EmailMessage
from io import BytesIO

import pytest
from PIL import Image

import extract_email as ee


def jpeg_bytes(w=400, h=300, colour=(120, 90, 70)):
    buf = BytesIO()
    Image.new("RGB", (w, h), colour).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def write_eml(path, parts, subject="Photos"):
    """parts: [(filename, bytes)]; a None filename means an inline part."""
    msg = EmailMessage()
    msg["From"] = "sender@example.com"
    msg["To"] = "me@example.com"
    msg["Subject"] = subject
    msg.set_content("see attached")
    for name, data in parts:
        kw = {"filename": name} if name else {}
        msg.add_attachment(data, maintype="image", subtype="jpeg", **kw)
    path.write_bytes(msg.as_bytes())
    return path


class TestJpegDimensions:
    @pytest.mark.parametrize("w,h", [(400, 300), (296, 640), (1, 1), (800, 600)])
    def test_reads_dimensions(self, w, h):
        assert ee.jpeg_dimensions(jpeg_bytes(w, h)) == (w, h)

    def test_rejects_non_jpeg(self):
        assert ee.jpeg_dimensions(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64) is None

    def test_handles_truncated_data(self):
        assert ee.jpeg_dimensions(jpeg_bytes()[:20]) is None

    def test_handles_empty(self):
        assert ee.jpeg_dimensions(b"") is None


class TestCollectImages:
    def test_finds_all_attachments(self, tmp_path):
        eml = write_eml(tmp_path / "m.eml", [
            ("a.jpg", jpeg_bytes()), ("b.jpg", jpeg_bytes(100, 100)),
        ])
        assert [n for n, _, _ in ee.collect_images(eml)] == ["a.jpg", "b.jpg"]

    def test_reports_dimensions(self, tmp_path):
        eml = write_eml(tmp_path / "m.eml", [("a.jpg", jpeg_bytes(296, 640))])
        assert ee.collect_images(eml)[0][2] == (296, 640)

    def test_decodes_rfc2047_filenames(self, tmp_path):
        # Yahoo sent these as =?UTF-8?b?UGljODQuanBn?= rather than plain text.
        eml = write_eml(tmp_path / "m.eml", [("Pic84.jpg", jpeg_bytes())])
        raw = eml.read_bytes().replace(b"Pic84.jpg", b"=?UTF-8?b?UGljODQuanBn?=")
        eml.write_bytes(raw)
        assert ee.collect_images(eml)[0][0] == "Pic84.jpg"

    def test_strips_directory_components_from_filenames(self, tmp_path):
        eml = write_eml(tmp_path / "m.eml", [("../../evil.jpg", jpeg_bytes())])
        assert ee.collect_images(eml)[0][0] == "evil.jpg"

    def test_ignores_non_image_parts(self, tmp_path):
        eml = write_eml(tmp_path / "m.eml", [("a.jpg", jpeg_bytes())])
        assert len(ee.collect_images(eml)) == 1

    def test_empty_email_yields_nothing(self, tmp_path):
        assert ee.collect_images(write_eml(tmp_path / "m.eml", [])) == []


class TestExclusionRules:
    def test_excludes_tiny_avatars(self):
        assert ee.is_excluded("Pic71.jpg", (100, 100)) is not None

    def test_excludes_mail_client_thumbnails(self):
        assert ee.is_excluded("thumbnail.jpg", (400, 865)) is not None

    def test_thumbnail_match_is_case_insensitive(self):
        assert ee.is_excluded("Thumbnail.JPG", (400, 865)) is not None

    def test_keeps_small_but_usable_photos(self):
        assert ee.is_excluded("Pic92.jpg", (400, 267)) is None

    def test_keeps_photos_right_at_the_threshold(self):
        assert ee.is_excluded("x.jpg", (ee.MIN_SHORT_EDGE, 900)) is None

    def test_judges_on_the_short_edge(self):
        # A long thin strip is still unusable even though one edge is large.
        assert ee.is_excluded("x.jpg", (2000, 40)) is not None

    def test_unknown_dimensions_are_kept(self):
        assert ee.is_excluded("x.jpg", None) is None


class TestExtractToDisk:
    def test_splits_kept_from_excluded(self, tmp_path):
        eml = write_eml(tmp_path / "m.eml", [
            ("good.jpg", jpeg_bytes(400, 300)),
            ("Pic71.jpg", jpeg_bytes(100, 100)),
            ("thumbnail.jpg", jpeg_bytes(400, 865)),
        ])
        out = tmp_path / "originals"
        ee.extract(eml, out)
        assert (out / "good.jpg").exists()
        assert (out / "_excluded" / "Pic71.jpg").exists()
        assert (out / "_excluded" / "thumbnail.jpg").exists()

    def test_deduplicates_identical_payloads(self, tmp_path):
        data = jpeg_bytes()
        eml = write_eml(tmp_path / "m.eml", [("a.jpg", data), ("b.jpg", data)])
        out = tmp_path / "originals"
        rows = ee.extract(eml, out)
        assert not (out / "b.jpg").exists()
        assert any("duplicate" in (r[3] or "") for r in rows)

    def test_is_idempotent(self, tmp_path):
        eml = write_eml(tmp_path / "m.eml", [("a.jpg", jpeg_bytes())])
        out = tmp_path / "originals"
        ee.extract(eml, out)
        ee.extract(eml, out)
        assert len(list(out.glob("*.jpg"))) == 1

    def test_idempotent_with_colliding_filenames(self, tmp_path):
        # Re-running must not keep inventing -2, -3, -4 copies.
        eml = write_eml(tmp_path / "m.eml", [
            ("image.jpg", jpeg_bytes(400, 300, (255, 0, 0))),
            ("image.jpg", jpeg_bytes(640, 480, (0, 0, 255))),
        ])
        out = tmp_path / "originals"
        ee.extract(eml, out)
        ee.extract(eml, out)
        assert len(list(out.glob("*.jpg"))) == 2

    def test_distinct_photos_sharing_a_filename_both_survive(self, tmp_path):
        # The failure this guards: dedup is by content, so two different
        # photos both named image.jpg pass it, then the second overwrites
        # the first while the manifest reports both as kept.
        eml = write_eml(tmp_path / "m.eml", [
            ("image.jpg", jpeg_bytes(400, 300, (255, 0, 0))),
            ("image.jpg", jpeg_bytes(640, 480, (0, 0, 255))),
        ])
        out = tmp_path / "originals"
        rows = ee.extract(eml, out)
        written = sorted(out.glob("*.jpg"))
        assert len(written) == 2, "a photo was overwritten"
        assert {Image.open(f).size for f in written} == {(400, 300), (640, 480)}
        # The manifest must name the files that actually exist.
        assert {r[0] for r in rows} == {f.name for f in written}

    def test_manifest_counts_match_the_filesystem(self, tmp_path):
        # Counting on "has a note" reported renamed photos as discarded:
        # three distinct photos sharing a name were announced as
        # "1 kept, 3 set aside" while _excluded/ was empty.
        eml = write_eml(tmp_path / "m.eml", [
            ("image.jpg", jpeg_bytes(400, 300, (255, 0, 0))),
            ("image.jpg", jpeg_bytes(400, 300, (0, 255, 0))),
            ("Pic71.jpg", jpeg_bytes(100, 100)),
        ])
        out = tmp_path / "originals"
        rows = ee.extract(eml, out)
        kept = sum(1 for r in rows if not r[2])
        excluded = sum(1 for r in rows if r[2])
        assert kept == len(list(out.glob("*.jpg")))
        assert excluded == len(list((out / "_excluded").glob("*.jpg")))
        assert (kept, excluded) == (2, 1)

    def test_printed_manifest_totals_match_the_filesystem(self, tmp_path, capsys):
        eml = write_eml(tmp_path / "m.eml", [
            ("image.jpg", jpeg_bytes(400, 300, (255, 0, 0))),
            ("image.jpg", jpeg_bytes(400, 300, (0, 255, 0))),
            ("Pic71.jpg", jpeg_bytes(100, 100)),
        ])
        out = tmp_path / "originals"
        ee.main([str(eml), "-o", str(out)])
        printed = capsys.readouterr().out
        n_kept = len(list(out.glob("*.jpg")))
        n_excl = len(list((out / "_excluded").glob("*.jpg")))
        assert f"{n_kept} photos ->" in printed, printed
        assert f"{n_excl} set aside ->" in printed, printed

    def test_does_not_modify_the_source_email(self, tmp_path):
        eml = write_eml(tmp_path / "m.eml", [("a.jpg", jpeg_bytes())])
        before = eml.read_bytes()
        ee.extract(eml, tmp_path / "originals")
        assert eml.read_bytes() == before
