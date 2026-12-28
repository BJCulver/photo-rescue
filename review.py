"""Shared HTML for the local review pages.

Both review pages are plain local files on purpose. These are family photos;
nothing here uploads them anywhere.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence

BASE_CSS = """
 :root{color-scheme:light dark;--bg:#f4f4f6;--fg:#111;--card:#fff;--mut:#666}
 @media (prefers-color-scheme:dark){
   :root{--bg:#151618;--fg:#eceff2;--card:#212326;--mut:#9aa0a6}}
 *{box-sizing:border-box}
 body{font:14px/1.5 -apple-system,system-ui,sans-serif;margin:0;padding:24px;
   background:var(--bg);color:var(--fg)}
 h1{font-size:19px;margin:0 0 4px}
 p.lede{margin:0 0 22px;color:var(--mut);max-width:70ch}
 figure{margin:0 0 20px;background:var(--card);border-radius:11px;padding:12px;
   box-shadow:0 1px 4px #0002}
 figcaption{margin-top:9px;font-size:12px;color:var(--mut)}
 figcaption b{color:var(--fg)}
"""

REVIEW_CSS = """
 .pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}
 @media (max-width:640px){.pair{grid-template-columns:1fr}}
 .pair span{display:block;font-size:11px;color:var(--mut);margin-bottom:5px;
   text-transform:uppercase;letter-spacing:.04em}
 .pair img{width:100%;height:auto;display:block;border-radius:6px;
   background:#0b0b0c}
 .pair img.raw{image-rendering:pixelated}
"""


def build(
    rows: Sequence[Mapping[str, object]], src_dir: str, out_dir: str
) -> str:
    """Before/after contact sheet for the upscaled set."""
    # Filenames come from mail attachments, so they are untrusted input.
    # detect_crops.build_html has always escaped; this did not.
    def esc(value: object) -> str:
        return html.escape(str(value), quote=True)

    cards = "".join(
        f'<figure><div class="pair">'
        f'<div><span>before &mdash; {r["src_w"]}&times;{r["src_h"]}</span>'
        f'<img class="raw" src="{esc(src_dir)}/{esc(r["name"])}" alt=""></div>'
        f'<div><span>after &mdash; {r["out_w"]}&times;{r["out_h"]}</span>'
        f'<img src="{esc(out_dir)}/{esc(r["name"])}" alt=""></div></div>'
        f'<figcaption><b>{esc(r["name"])}</b> &middot; {r["scale"]:.1f}&times;'
        f'{" &middot; cropped" if r["cropped"] else ""}</figcaption>'
        f"</figure>"
        for r in rows
    )
    return (
        '<!doctype html><meta charset="utf-8"><title>Upscale review</title>'
        f"<style>{BASE_CSS}{REVIEW_CSS}</style>"
        f"<h1>Upscale review &mdash; {len(rows)} photos</h1>"
        '<p class="lede">Left is the original at its true pixel size, blown up '
        "without smoothing so you can see what we started with. Right is the "
        "output. Judge these on a TV as well as here &mdash; artifacts read "
        "differently at distance.</p>"
        f"{cards}"
    )
