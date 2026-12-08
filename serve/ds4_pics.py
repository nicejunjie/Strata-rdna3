"""serve/ds4_pics.py - DeepSeek-V4.1's pictures, handed to the vision tower inside the engine.

The Qwen families read a picture outside the engine (`strata-vision` + the model's mmproj file) and give the
engine the encoder's embedding rows. DeepSeek-V4.1 carries the tower itself (src/dsv41/ds4_vision.cu), so the
server sends the pixels instead: one `DSI1` file with every picture's position in the prompt, its pixel size and
its RGB rows, and the prompt carries the image token once per row of that picture's span. tools/dsv41/mkimg.py
writes the same shape for the engine's own tests, and `read_pics` (src/dsv41/ds4_main.cpp) reads it back.

The pixel size is the checkpoint's own plan (its inference/image_processor.py): round both sides up to whole
patches, keep the aspect ratio, pad the short side with grey, shrink until the span fits `max_image_tokens`.
The engine re-derives the grid from the size it is handed - n_h = ceil(h/patch/merge), n_w = ceil(w/patch/merge),
span = n_h*(n_w+1)+2 - and refuses a span the prompt does not carry ("a picture's span does not start at an
image token of the prompt"), so both sides of that formula have to agree exactly.
"""
from __future__ import annotations

import atexit
import math
import struct
from pathlib import Path

GREY = (127, 127, 127)          # (the checkpoint's own pad colour, ImageOps.pad in image_processor.py)

# A picture is refused before it is decoded when it is bigger than this: Pillow's own guard only warns above
# about 89 MP, and a 100 MP client picture would be decoded whole - hundreds of MB in RAM - only for plan() to
# shrink it to the tower's span.  ds4.txt's vision.max_pixels overrides it (config.json can carry the key).
MAX_PIXELS = 40_000_000

# ds4.txt's keys this needs; vision_pack.py writes them from the checkpoint's vision_config
NEED = ("patch_size", "downsample_ratio", "max_image_tokens")


def geometry(pack: Path | str | None) -> dict | None:
    """The pack's vision geometry and its image token, read from ds4.txt. None: this pack has no vision tower,
    and the server offers no pictures (the engine says the same: "this engine has no vision tower")."""
    if not pack:
        return None
    txt = Path(pack) / "ds4.txt"
    if not txt.is_file():
        return None
    g: dict = {}
    for line in txt.read_text(encoding="utf-8").splitlines():
        k, _, v = line.partition(" ")
        try:
            if k == "image_token_id":
                g["image_token"] = int(v)
            elif k.startswith("vision."):
                s = k[len("vision."):]
                g[s] = float(v) if "." in v else int(v)
        except ValueError:
            continue
    if "image_token" not in g or not g.get("num_hidden_layers") or any(not g.get(k) for k in NEED):
        return None
    g.setdefault("min_pixels", 0)
    g["max_wh_ratio"] = g.get("max_wh_ratio") or 0        # (config.json's null: no limit)
    return g


def _grid(h: int, w: int, g: dict) -> tuple[int, int]:
    """The aligner's token grid for a pixel size of h x w."""
    p, m = g["patch_size"], g["downsample_ratio"]
    return math.ceil((h // p) / m), math.ceil((w // p) / m)


def _solve(height: int, width: int, g: dict) -> tuple[int, int]:
    """Largest aspect-preserving pixel size whose span still fits max_image_tokens (solve_resize_ratio)."""
    p, m, n = g["patch_size"], g["downsample_ratio"], g["max_image_tokens"]
    r = height / width
    max_w = math.sqrt((n - 2) / r + 0.25) - 0.5
    max_h = max_w * r
    cell = p * m
    if max_w < 1.0:                       # very tall: one column
        return ((n - 2) // 2 * cell, cell)
    if max_h < 1.0:                       # very wide: one row
        return (cell, (n - 3) * cell)
    beta = min(math.floor(max_w) * cell / width, math.floor(max_h) * cell / height)
    return math.floor(height * beta / p) * p, math.floor(width * beta / p) * p


def plan(width: int, height: int, g: dict) -> tuple[int, int, int]:
    """(best_width, best_height, span) for a picture of width x height - both sides whole patches."""
    p = g["patch_size"]
    if g["max_wh_ratio"] and width > height * g["max_wh_ratio"]:
        width = height * g["max_wh_ratio"]
    if 0 < width * height < g["min_pixels"]:
        r = (g["min_pixels"] / (width * height)) ** 0.5
        width, height = int(width * r), int(height * r)
    bw, bh = math.ceil(width / p) * p, math.ceil(height / p) * p
    n_h, n_w = _grid(bh, bw, g)
    if n_h * (n_w + 1) + 2 > g["max_image_tokens"]:
        bh, bw = _solve(height, width, g)
        n_h, n_w = _grid(bh, bw, g)
    return int(bw), int(bh), n_h * (n_w + 1) + 2


def prepare(source, g: dict) -> dict:
    """A picture's bytes (or a path/URL to read) -> {"width", "height", "span", "rgb"} for the engine.
    Needs Pillow: the plan is arithmetic, but the resize and the grey padding are not."""
    import io

    data = source if isinstance(source, (bytes, bytearray)) else _load(source)
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ValueError("DeepSeek's pictures need Pillow (python -m pip install pillow)") from None
    try:
        with Image.open(io.BytesIO(data)) as im:
            limit = int(g.get("max_pixels") or MAX_PIXELS)
            src_w, src_h = im.size
            if src_w * src_h > limit:                   # before load(): a 100 MP picture must not reach RAM
                raise ValueError(f"the image is too large: {src_w}x{src_h} = "
                                 f"{src_w * src_h / 1_000_000:.0f} megapixels, over {limit // 1_000_000}")
            im.load()
            im = ImageOps.exif_transpose(im)              # the camera's orientation tag, applied (#1229)
            if im.mode != "RGB":
                im = im.convert("RGB")
            src_w, src_h = im.size
            bw, bh, span = plan(src_w, src_h, g)
            if g["max_wh_ratio"] and src_w >= g["max_wh_ratio"] * src_h:
                im = im.resize((bw, bh))
            else:
                im = ImageOps.pad(im, (bw, bh), color=GREY)
    except ValueError:
        raise
    except Exception as e:                                # noqa: BLE001 - the client's picture is the problem
        raise ValueError(f"the image could not be read ({e})") from None
    return {"width": bw, "height": bh, "span": span, "rgb": im.tobytes()}


def positions(pics: list, ids: list, image_token: int) -> tuple[list, list]:
    """The prompt's image token raised to each picture's span rows, with every picture's position in the prompt
    kept in its "start".  The template writes one token per image block and refuses a text block that holds that
    token, so every image token of the prompt is one of these pictures, in order.

    The pictures are copied before their position is written: one and the same dict twice - a tool picture
    appearing twice in a conversation, prepared once by the note check - would otherwise carry the second
    position twice, and the engine would put both copies of its pixels at one prompt place.
    -> (the copied pictures, the expanded prompt)."""
    placed, out, k = [dict(p) for p in pics], [], 0
    for t in ids:
        if t == image_token and k < len(placed):
            placed[k]["start"] = len(out)
            out += [t] * placed[k]["span"]
            k += 1
        else:
            out.append(t)
    if k != len(placed):
        raise ValueError("the prompt and its images do not match")
    return placed, out


def _load(source) -> bytes:
    """Bytes of a path or a URL - the same reader the encoder's path uses, so a data:/http(s): source behaves."""
    from serve.server import Vision

    return Vision.load(source)


def path(d: Path, pics: list) -> Path:
    """Where this request's `DSI1` file will be written: picked and kept in `embeddings.path` before write(), so a
    half-written file is found by the cleanup that deletes it (as the encoder's path does)."""
    from serve.server import combined_embeddings_path

    return combined_embeddings_path(d, sum(16 + len(p["rgb"]) for p in pics))


def write(out: Path, pics: list) -> None:
    """The `DSI1` file a GENI line names: magic, the count, then per picture its prompt position (int64), its
    width and height (int32) and width*height*3 RGB bytes. The engine deletes it when the request ends (the
    caller keeps the path in `embeddings.path`, as the encoder's path does)."""
    with open(out, "wb") as f:
        f.write(b"DSI1" + struct.pack("<i", len(pics)))
        for p in pics:
            f.write(struct.pack("<qii", p["start"], p["width"], p["height"]))
            f.write(p["rgb"])


_DIR: Path | None = None


def temp_dir() -> Path:
    """Where the DSI1 files live: the same rule as the encoder's directory (no space in the path - the GENI line
    is split at spaces).  One directory for the process, not one per server: the request's own files go with the
    request, and the directory is removed at exit while it is empty."""
    global _DIR
    if _DIR is None:
        from serve.server import Vision

        _DIR = Vision.work_dir()
        atexit.register(_remove_dir)
    return _DIR


def _remove_dir() -> None:
    if _DIR is not None:
        try:
            _DIR.rmdir()                                # only when empty; a live request's file keeps it
        except OSError:
            pass
