#!/usr/bin/env python3
"""Drag-to-adjust crop editor. Saves straight back to crops.json.

    ./.venv/bin/python crop_editor.py

Opens a local page showing every photo with its proposed crop. Drag a new
rectangle over any photo to replace its crop, or mark it "no crop". Press
Save and crops.json is rewritten in place -- no hand-editing coordinates,
and the result survives re-running the other scripts.

The automatic detector in detect_crops.py gets most screenshots roughly
right but leaves slivers of phone UI behind, and no threshold tuning fixed
that without also cropping real photos. Ten seconds of dragging per photo is
a better trade than a detector that is wrong in ways nobody notices until
the service.
"""

from __future__ import annotations

import argparse
import json
import secrets
import socketserver
import sys
import threading
import webbrowser
from collections.abc import Sequence
from http.server import SimpleHTTPRequestHandler
from pathlib import Path

import photos

PAGE = r"""<!doctype html><meta charset="utf-8"><title>Crop editor</title>
<style>
 :root{color-scheme:light dark;--bg:#f4f4f6;--fg:#111;--card:#fff;--mut:#666}
 @media (prefers-color-scheme:dark){
   :root{--bg:#151618;--fg:#eceff2;--card:#212326;--mut:#9aa0a6}}
 *{box-sizing:border-box}
 body{font:14px/1.5 -apple-system,system-ui,sans-serif;margin:0;
   background:var(--bg);color:var(--fg)}
 header{position:sticky;top:0;z-index:9;background:var(--bg);
   padding:18px 24px 14px;border-bottom:1px solid #8884}
 h1{margin:0 0 4px;font-size:18px}
 p{margin:0;color:var(--mut);max-width:70ch}
 .bar{display:flex;gap:10px;align-items:center;margin-top:12px;flex-wrap:wrap}
 button{font:inherit;padding:7px 14px;border-radius:7px;border:1px solid #8886;
   background:var(--card);color:var(--fg);cursor:pointer}
 button.primary{background:#2f6fed;border-color:#2f6fed;color:#fff;
   font-weight:600}
 button:disabled{opacity:.5;cursor:default}
 #status{color:var(--mut)}
 .grid{display:grid;gap:18px;padding:22px 24px 60px;
   grid-template-columns:repeat(auto-fill,minmax(250px,1fr))}
 figure{margin:0;background:var(--card);border-radius:11px;padding:11px;
   box-shadow:0 1px 4px #0002}
 figure.none .stage{opacity:.45}
 .stage{position:relative;width:100%;background:#0b0b0c;border-radius:7px;
   overflow:hidden;cursor:crosshair;touch-action:none;user-select:none}
 .stage img{display:block;width:100%;height:auto;pointer-events:none}
 .box{position:absolute;border:2px solid #39e07a;pointer-events:none;
   box-shadow:0 0 0 9999px rgba(0,0,0,.6)}
 figure.none .box{display:none}
 .meta{display:flex;justify-content:space-between;gap:8px;margin-top:8px;
   font-size:12px;color:var(--mut)}
 .meta b{color:var(--fg)}
 .acts{display:flex;gap:6px;margin-top:7px}
 .acts button{flex:1;padding:4px 6px;font-size:12px}
</style>
<header>
  <h1>Crop editor</h1>
  <p><b>Drag a rectangle</b> over any photo to set its crop. Check that
  nothing clips a face or the top of a head. Photos marked <i>no crop</i> are
  used whole. Changes are only written when you press Save.</p>
  <div class="bar">
    <button class="primary" id="save">Save crops.json</button>
    <button id="allnone">Mark all &ldquo;no crop&rdquo;</button>
    <button id="reset">Reset all to detected</button>
    <span id="status"></span>
  </div>
</header>
<div class="grid" id="grid"></div>
<script>
const DATA = __DATA__;
const TOKEN = "__TOKEN__";
const state = {};
DATA.forEach(d => state[d.name] = d.crop ? d.crop.slice() : null);

const grid = document.getElementById('grid');
const status = document.getElementById('status');

function render(d){
  const fig = document.createElement('figure');
  const c = state[d.name];
  fig.className = c ? '' : 'none';
  fig.innerHTML = `
    <div class="stage" style="aspect-ratio:${d.w}/${d.h}">
      <img src="img/${encodeURIComponent(d.name)}" alt="" draggable="false">
      <div class="box"></div>
    </div>
    <div class="meta"><b>${d.name}</b><span class="dims"></span></div>
    <div class="acts">
      <button data-act="none">No crop</button>
      <button data-act="reset">Reset</button>
    </div>`;
  const stage = fig.querySelector('.stage');
  const box = fig.querySelector('.box');
  const dims = fig.querySelector('.dims');

  function paint(){
    const c = state[d.name];
    fig.className = c ? '' : 'none';
    if(!c){ dims.textContent = `${d.w}×${d.h} whole`; return; }
    const [x0,y0,x1,y1] = c;
    box.style.left   = 100*x0/d.w + '%';
    box.style.top    = 100*y0/d.h + '%';
    box.style.width  = 100*(x1-x0)/d.w + '%';
    box.style.height = 100*(y1-y0)/d.h + '%';
    dims.textContent = `${x1-x0}×${y1-y0}`;
  }

  let start = null;
  stage.addEventListener('pointerdown', e => {
    stage.setPointerCapture(e.pointerId);
    const r = stage.getBoundingClientRect();
    start = [(e.clientX-r.left)/r.width*d.w, (e.clientY-r.top)/r.height*d.h];
  });
  stage.addEventListener('pointermove', e => {
    if(!start) return;
    const r = stage.getBoundingClientRect();
    const nx = (e.clientX-r.left)/r.width*d.w, ny = (e.clientY-r.top)/r.height*d.h;
    const x0 = Math.max(0, Math.round(Math.min(start[0], nx)));
    const x1 = Math.min(d.w, Math.round(Math.max(start[0], nx)));
    const y0 = Math.max(0, Math.round(Math.min(start[1], ny)));
    const y1 = Math.min(d.h, Math.round(Math.max(start[1], ny)));
    if(x1-x0 > 8 && y1-y0 > 8){ state[d.name] = [x0,y0,x1,y1]; paint(); dirty(); }
  });
  const stop = () => { start = null; };
  stage.addEventListener('pointerup', stop);
  stage.addEventListener('pointercancel', stop);

  fig.querySelectorAll('.acts button').forEach(b =>
    b.addEventListener('click', () => {
      state[d.name] = b.dataset.act === 'none' ? null
                    : (d.crop ? d.crop.slice() : null);
      paint(); dirty();
    }));

  paint();
  grid.appendChild(fig);
}
DATA.forEach(render);

let isDirty = false;
function dirty(){ isDirty = true; status.textContent = 'unsaved changes'; }
window.addEventListener('beforeunload', e => { if(isDirty) e.preventDefault(); });

document.getElementById('save').addEventListener('click', async () => {
  status.textContent = 'saving...';
  const r = await fetch('/crops.json', {
    method:'POST',
    headers:{'Content-Type':'application/json','X-Edit-Token':TOKEN},
    body: JSON.stringify(state, null, 2)
  });
  if(r.ok){ isDirty = false;
    const n = Object.values(state).filter(Boolean).length;
    status.textContent = `saved — ${n} crops`; }
  else status.textContent = 'save failed: ' + r.status;
});
document.getElementById('allnone').addEventListener('click', () => {
  Object.keys(state).forEach(k => state[k] = null);
  grid.innerHTML=''; DATA.forEach(render); dirty();
});
document.getElementById('reset').addEventListener('click', () => {
  DATA.forEach(d => state[d.name] = d.crop ? d.crop.slice() : null);
  grid.innerHTML=''; DATA.forEach(render); dirty();
});
</script>
"""


def make_handler(
    root: Path, crops_path: Path, page: str, token: str
) -> type[SimpleHTTPRequestHandler]:
    """Serve only the image directory, and gate writes on a per-run token.

    root is the image folder, not the project, so the .eml, crops.json and
    .venv are never reachable over HTTP. The token means another page open
    in the same browser cannot silently POST over the user's crops.
    """

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root), **kw)

        def log_message(self, *a):
            pass

        def send_head(self):
            # Images are addressed as /img/<name>; nothing else is served.
            # An earlier version returned a path containing a NUL byte here
            # to force a 404, which escaped as an uncaught ValueError --
            # every browser's unprompted /favicon.ico printed a traceback.
            if not self.path.startswith("/img/"):
                self.send_error(404, "Not Found")
                return None
            return super().send_head()

        def translate_path(self, path):
            prefix = "/img/"
            if path.startswith(prefix):
                path = path[len(prefix) - 1:]
            return super().translate_path(path)

        def check_host(self) -> bool:
            """Reject requests not addressed to loopback.

            Binding to 127.0.0.1 does not stop DNS rebinding: a remote page
            can resolve its own name to loopback and reach this server.
            """
            host = self.headers.get("Host", "").rsplit(":", 1)[0].strip("[]")
            if host in ("127.0.0.1", "localhost", "::1", ""):
                return True
            self.send_error(403, "unexpected Host header")
            return False

        def do_GET(self):
            if not self.check_host():
                return
            if self.path in ("/", "/index.html"):
                body = page.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def do_POST(self):
            if not self.check_host():
                return
            if self.path != "/crops.json":
                self.send_error(404)
                return
            if not secrets.compare_digest(
                self.headers.get("X-Edit-Token", ""), token
            ):
                self.send_error(403, "bad edit token")
                return
            n = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(n))
            except json.JSONDecodeError as e:
                self.send_error(400, str(e))
                return
            crops_path.write_text(json.dumps(data, indent=2) + "\n")
            kept = sum(1 for v in data.values() if v)
            print(f"saved {crops_path} -- {kept} crops")
            self.send_response(204)
            self.end_headers()

    return Handler


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-i", "--input", type=Path, default=Path("originals"))
    ap.add_argument("-j", "--json", type=Path, default=Path("crops.json"))
    ap.add_argument("-p", "--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args(argv)

    if not args.json.exists():
        raise SystemExit(f"{args.json} not found -- run detect_crops.py first")

    # Imported late so --help works without Pillow installed.
    from PIL import Image, ImageOps

    try:
        crops = photos.load_crops(args.json)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    data = []
    for name, crop in crops.items():
        p = args.input / name
        if not p.exists():
            continue
        # Oriented size, matching detect_crops and upscale.load. The <img>
        # the browser renders is oriented too, so a raw size here would
        # draw the crop box against the wrong aspect ratio.
        with Image.open(p) as opened:
            w, h = ImageOps.exif_transpose(opened).size
        data.append({"name": name, "w": w, "h": h, "crop": crop})

    token = secrets.token_urlsafe(16)
    page = PAGE.replace("__DATA__", json.dumps(data)).replace("__TOKEN__", token)
    handler = make_handler(
        args.input.resolve(), args.json.resolve(), page, token
    )

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as srv:
        url = f"http://127.0.0.1:{args.port}/"
        print(f"crop editor at {url}")
        print("drag a rectangle on any photo, then press Save. ctrl-c to quit.")
        if not args.no_open:
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
