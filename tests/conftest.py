import random

import pytest
from PIL import Image


def noise(w, h, base=(130, 110, 95), spread=55, seed=0):
    """A stand-in for photographic content: busy, mid-toned, no flat runs."""
    rng = random.Random(seed)
    im = Image.new("RGB", (w, h))
    im.putdata([
        tuple(min(255, max(0, c + rng.randint(-spread, spread))) for c in base)
        for _ in range(w * h)
    ])
    return im


@pytest.fixture
def photo():
    return noise


@pytest.fixture
def screenshot(tmp_path):
    """Build a fake phone screenshot: photo centred in a coloured frame."""
    def make(name="shot.jpg", size=(296, 640), photo_box=(0, 150, 296, 450),
             bg=(0, 0, 0), seed=1):
        w, h = size
        im = Image.new("RGB", (w, h), bg)
        x0, y0, x1, y1 = photo_box
        im.paste(noise(x1 - x0, y1 - y0, seed=seed), (x0, y0))
        p = tmp_path / name
        im.save(p, quality=96)
        return p
    return make
