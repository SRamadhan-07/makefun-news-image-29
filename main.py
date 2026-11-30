#!/usr/bin/env python3
"""THE WORLD IN ONE DAY -- the world news of Sunday 29 November 2026
on a single newspaper front page.

The program composes the page from four photographic panels held in
the repository (AI-generated art, prompted to carry no text of any
kind) and draws every letter itself with a hand-authored stroke font,
so nothing on the page can be garbled. It renders on a supersampled
canvas, quantises to a 256-colour palette with ordered dithering, and
writes an indexed PNG to /output/entry.png (or
$MAKEFUN_OUTPUT_DIR/entry.png). Standard library only, no network,
and byte-for-byte deterministic: every run writes the same file.

Stories (all cross-checked in at least two reputable outlets on the
day; contested figures keep their attribution in the copy itself):
Spain's election ends eight years of Sanchez, Myanmar airstrikes
reported by opposition groups, Houthi claims on Saudi targets,
Shenzhou-23's return with the first Pakistani in orbit, the Afghan
school blast, Israel's collapsed unity talks, the Crete migrant
surge, the Los Angeles quake, Ukraine-Russia attacks, and France's
Nations Championship win, plus a bottom strip of four briefs.
"""

import os
import struct
import zlib
from pathlib import Path

# ---------------------------------------------------------------- PNG in

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def read_png_rgb(path):
    """Decode an 8-bit, non-interlaced PNG to (width, height, RGB bytes).

    Handles every filter type and the colour types the asset pipeline
    can meet (RGB, RGBA, greyscale, palette). Raises ValueError on
    anything else rather than guessing.
    """
    data = Path(path).read_bytes()
    if data[:8] != _PNG_SIG:
        raise ValueError(f"{path}: not a PNG file")
    pos = 8
    idat = bytearray()
    palette = None
    width = height = bit_depth = colour = interlace = None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            (width, height, bit_depth, colour, _comp, _filt,
             interlace) = struct.unpack(">IIBBBBB", chunk)
        elif kind == b"PLTE":
            palette = chunk
        elif kind == b"IDAT":
            idat += chunk
        elif kind == b"IEND":
            break
    if bit_depth != 8 or interlace:
        raise ValueError(f"{path}: unsupported PNG encoding")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colour]
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    out = bytearray(width * height * 3)
    prev = bytearray(stride)
    p = 0
    for y in range(height):
        filt = raw[p]
        p += 1
        line = bytearray(raw[p:p + stride])
        p += stride
        if filt == 1:  # Sub
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif filt == 2:  # Up
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif filt == 3:  # Average
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filt == 4:  # Paeth
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 0xFF
        base = y * width * 3
        if colour == 2:
            out[base:base + stride] = line
        elif colour == 6:
            for x in range(width):
                s = 4 * x
                out[base + 3 * x:base + 3 * x + 3] = line[s:s + 3]
        elif colour == 0:
            for x in range(width):
                g = line[x]
                out[base + 3 * x] = g
                out[base + 3 * x + 1] = g
                out[base + 3 * x + 2] = g
        elif colour == 3:
            for x in range(width):
                s = 3 * line[x]
                out[base + 3 * x:base + 3 * x + 3] = palette[s:s + 3]
        else:  # greyscale + alpha: keep the grey, drop the alpha
            for x in range(width):
                g = line[2 * x]
                out[base + 3 * x] = g
                out[base + 3 * x + 1] = g
                out[base + 3 * x + 2] = g
        prev = line
    return width, height, bytes(out)


# ---------------------------------------------------------------- canvas

SS = 2                      # supersampling factor
PAGE_W = 1024               # final page size in pixels
PAGE_H = 1024
CW = PAGE_W * SS            # canvas size
CH = PAGE_H * SS

PAPER = (247, 242, 231)
INK = (26, 21, 16)
RED = (178, 34, 28)
FAINT = (96, 88, 78)


class Canvas:
    """An RGB canvas at SS times the final size, paper-coloured."""

    def __init__(self):
        self.px = bytearray(bytes(PAPER) * (CW * CH))

    def span(self, x0, x1, y, rgb):
        """Fill one canvas row between two canvas x coordinates."""
        if y < 0 or y >= CH:
            return
        x0 = max(0, x0)
        x1 = min(CW - 1, x1)
        if x1 < x0:
            return
        i = (y * CW + x0) * 3
        n = (x1 - x0 + 1) * 3
        self.px[i:i + n] = bytes(rgb) * (x1 - x0 + 1)

    def fill_rect(self, x, y, w, h, rgb):
        """Fill a rectangle given in final-page coordinates."""
        x0 = int(round(x * SS))
        y0 = int(round(y * SS))
        x1 = int(round((x + w) * SS))
        y1 = int(round((y + h) * SS))
        row = bytes(rgb) * (x1 - x0)
        for yy in range(y0, y1):
            i = (yy * CW + x0) * 3
            self.px[i:i + len(row)] = row

    def frame(self, x, y, w, h, rgb, t=1.6):
        """Draw a rectangular outline in final-page coordinates."""
        self.fill_rect(x, y, w, t, rgb)
        self.fill_rect(x, y + h - t, w, t, rgb)
        self.fill_rect(x, y, t, h, rgb)
        self.fill_rect(x + w - t, y, t, h, rgb)

    def paste(self, img, iw, ih, dx, dy):
        """Paste a stored image (exactly SS times its display size)
        with its top-left corner at final-page coordinates dx, dy."""
        x0 = int(round(dx * SS))
        y0 = int(round(dy * SS))
        rowlen = iw * 3
        for yy in range(ih):
            s = yy * rowlen
            d = ((y0 + yy) * CW + x0) * 3
            self.px[d:d + rowlen] = img[s:s + rowlen]


# ---------------------------------------------------------------- font
# A hand-authored stroke font. Each glyph is a list of strokes; each
# stroke is a list of (x, y) points on a grid 4 units wide and 7 units
# tall, y measured up from the baseline. Cap height is 7 units.

FONT = {
    "A": [[(0, 0), (2, 7), (4, 0)], [(0.9, 2.6), (3.1, 2.6)]],
    "Á": [[(0, 0), (2, 7), (4, 0)], [(0.9, 2.6), (3.1, 2.6)],
          [(1.7, 7.9), (2.9, 8.9)]],
    "B": [[(0, 0), (0, 7)],
          [(0, 7), (2.4, 7), (3.5, 6.1), (3.5, 4.7), (2.4, 3.8), (0, 3.8)],
          [(0, 3.8), (2.6, 3.8), (3.7, 2.8), (3.7, 1.1), (2.6, 0), (0, 0)]],
    "C": [[(3.8, 5.6), (2.9, 6.7), (1.5, 7), (0.5, 6.2), (0, 4.2),
           (0, 2.8), (0.5, 0.8), (1.5, 0), (2.9, 0.3), (3.8, 1.4)]],
    "D": [[(0, 0), (0, 7)],
          [(0, 7), (2.2, 7), (3.6, 5.4), (3.9, 3.5), (3.6, 1.6),
           (2.2, 0), (0, 0)]],
    "E": [[(3.6, 7), (0, 7), (0, 0), (3.8, 0)], [(0, 3.8), (2.9, 3.8)]],
    "F": [[(0, 0), (0, 7), (3.8, 7)], [(0, 3.8), (2.8, 3.8)]],
    "G": [[(3.8, 5.6), (2.9, 6.7), (1.5, 7), (0.5, 6.2), (0, 4.2),
           (0, 2.8), (0.5, 0.8), (1.5, 0), (3, 0), (3.9, 0.9),
           (3.9, 3.3), (2.3, 3.3)]],
    "H": [[(0, 0), (0, 7)], [(4, 0), (4, 7)], [(0, 3.8), (4, 3.8)]],
    "I": [[(2, 0), (2, 7)], [(0.6, 7), (3.4, 7)], [(0.6, 0), (3.4, 0)]],
    "J": [[(0.6, 7), (3.4, 7)],
          [(3.4, 7), (3.4, 1.3), (2.4, 0), (1, 0), (0.1, 1.2)]],
    "K": [[(0, 0), (0, 7)], [(3.9, 7), (0.2, 3.6)], [(0.9, 4.4), (4, 0)]],
    "L": [[(0, 7), (0, 0), (3.8, 0)]],
    "M": [[(0, 0), (0, 7), (2, 3.4), (4, 7), (4, 0)]],
    "N": [[(0, 0), (0, 7), (4, 0), (4, 7)]],
    "O": [[(1.2, 0), (0.3, 0.7), (0, 2.2), (0, 4.8), (0.3, 6.3),
           (1.2, 7), (2.8, 7), (3.7, 6.3), (4, 4.8), (4, 2.2),
           (3.7, 0.7), (2.8, 0), (1.2, 0)]],
    "P": [[(0, 0), (0, 7)],
          [(0, 7), (2.6, 7), (3.7, 6), (3.7, 4.6), (2.6, 3.7), (0, 3.7)]],
    "Q": [[(1.2, 0), (0.3, 0.7), (0, 2.2), (0, 4.8), (0.3, 6.3),
           (1.2, 7), (2.8, 7), (3.7, 6.3), (4, 4.8), (4, 2.2),
           (3.7, 0.7), (2.8, 0), (1.2, 0)], [(2.6, 2.2), (4.2, -0.4)]],
    "R": [[(0, 0), (0, 7)],
          [(0, 7), (2.6, 7), (3.7, 6), (3.7, 4.6), (2.6, 3.7), (0, 3.7)],
          [(2.2, 3.7), (4, 0)]],
    "S": [[(3.7, 6.1), (2.8, 6.9), (1.4, 7), (0.4, 6.1), (0.3, 4.9),
           (1.2, 4), (2.8, 3.4), (3.7, 2.5), (3.8, 1.1), (2.9, 0.2),
           (1.3, 0), (0.3, 0.9)]],
    "T": [[(0, 7), (4, 7)], [(2, 7), (2, 0)]],
    "U": [[(0, 7), (0, 1.6), (0.6, 0.4), (1.6, 0), (2.4, 0),
           (3.4, 0.4), (4, 1.6), (4, 7)]],
    "V": [[(0, 7), (2, 0), (4, 7)]],
    "W": [[(0, 7), (0.9, 0), (2, 4.6), (3.1, 0), (4, 7)]],
    "X": [[(0, 0), (4, 7)], [(0, 7), (4, 0)]],
    "Y": [[(0, 7), (2, 4)], [(4, 7), (2, 4)], [(2, 4), (2, 0)]],
    "Z": [[(0, 7), (4, 7), (0, 0), (4, 0)]],
    "0": [[(1.1, 0), (0.3, 0.8), (0, 2.4), (0, 4.6), (0.3, 6.2),
           (1.1, 7), (2.9, 7), (3.7, 6.2), (4, 4.6), (4, 2.4),
           (3.7, 0.8), (2.9, 0), (1.1, 0)]],
    "1": [[(1.2, 5.6), (2.4, 7), (2.4, 0)], [(0.8, 0), (3.6, 0)]],
    "2": [[(0.3, 5.9), (1.1, 6.9), (2.7, 6.9), (3.7, 5.9), (3.6, 4.4),
           (0.2, 0), (3.9, 0)]],
    "3": [[(0.4, 6.2), (1.4, 7), (2.8, 6.8), (3.4, 5.6), (2.7, 4.2),
           (1.5, 3.9)],
          [(1.5, 3.9), (2.9, 3.6), (3.7, 2.4), (3.5, 1), (2.4, 0.1),
           (1, 0), (0.2, 0.9)]],
    "4": [[(2.6, 0), (2.6, 7), (0, 2.2), (4, 2.2)]],
    "5": [[(3.7, 7), (0.5, 7), (0.3, 4.3), (1.2, 3.9), (2.8, 3.7),
           (3.7, 2.6), (3.6, 1.1), (2.5, 0), (0.9, 0.1), (0.2, 1)]],
    "6": [[(3.4, 6.3), (2.2, 7), (1, 6.2), (0.2, 4.4), (0, 2.2),
           (0.6, 0.7), (1.7, 0), (3, 0.3), (3.8, 1.5), (3.6, 3),
           (2.6, 3.9), (1.2, 3.8), (0.2, 2.8)]],
    "7": [[(0.2, 7), (4, 7), (1.8, 0)]],
    "8": [[(2, 3.9), (1, 4.2), (0.4, 5.4), (0.7, 6.5), (1.8, 7),
           (3, 6.6), (3.6, 5.5), (3.2, 4.3), (2, 3.9), (0.9, 3.4),
           (0.3, 2.2), (0.6, 0.8), (1.7, 0), (3.1, 0.1), (3.8, 1.1),
           (3.6, 2.6), (2.9, 3.4), (2, 3.9)]],
    "9": [[(0.6, 0.7), (1.8, 0), (3, 0.8), (3.8, 2.6), (4, 4.8),
           (3.4, 6.3), (2.3, 7), (1, 6.7), (0.2, 5.5), (0.4, 4),
           (1.4, 3.1), (2.8, 3.2), (3.9, 4.2)]],
    ".": [[(2, 0), (2, 0.5)]],
    ",": [[(2.3, 0.6), (1.9, -0.9)]],
    ";": [[(2, 2.6), (2, 3.1)], [(2.3, 0.6), (1.9, -0.9)]],
    ":": [[(2, 4.8), (2, 5.3)], [(2, 1), (2, 1.5)]],
    "'": [[(2.1, 7), (1.9, 5.9)]],
    "-": [[(0.7, 3.4), (3.3, 3.4)]],
    "·": [[(2, 3.2), (2, 3.7)]],
    "/": [[(0.6, 0), (3.6, 7.4)]],
    "(": [[(3.2, 7.4), (1.6, 5.4), (1.2, 3.5), (1.6, 1.4), (3.2, -0.4)]],
    ")": [[(0.8, 7.4), (2.4, 5.4), (2.8, 3.5), (2.4, 1.4), (0.8, -0.4)]],
    "+": [[(2, 1.6), (2, 5.4)], [(0.5, 3.5), (3.5, 3.5)]],
    "!": [[(2, 7), (2, 2)], [(2, 0), (2, 0.5)]],
    "?": [[(0.4, 5.8), (1.2, 6.9), (2.8, 6.8), (3.6, 5.6), (3.2, 4.2),
           (2, 3.4), (2, 2.2)], [(2, 0), (2, 0.5)]],
}

ADVANCE = 5.3       # grid units per character cell
SPACE_ADVANCE = 3.6  # grid units for a space


# ---------------------------------------------------------------- text

_span_cache = {}


def _circle_spans(radius):
    """Row spans of a filled circle, cached per rounded radius."""
    key = int(radius * 4)
    spans = _span_cache.get(key)
    if spans is None:
        r = key / 4.0
        spans = []
        ri = int(r)
        for dy in range(-ri, ri + 1):
            dx = int((r * r - dy * dy) ** 0.5)
            spans.append((dy, dx))
        _span_cache[key] = spans
    return spans


def _stamp(cv, cx, cy, radius, rgb):
    for dy, dx in _circle_spans(radius):
        cv.span(int(cx - dx), int(cx + dx), int(cy + dy), rgb)


def _stroke(cv, points, scale, ox, oy, half, rgb):
    """Draw one polyline stroke; points are font units, (ox, oy) is the
    canvas position of the glyph origin on the baseline."""
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        ax, ay = ox + x1 * scale, oy - y1 * scale
        bx, by = ox + x2 * scale, oy - y2 * scale
        dist = max(abs(bx - ax), abs(by - ay))
        steps = max(1, int(dist / max(1.0, half * 0.7)))
        for i in range(steps + 1):
            t = i / steps
            _stamp(cv, ax + (bx - ax) * t, ay + (by - ay) * t, half, rgb)


def text_width(text, cap):
    """Width in final-page pixels of a string at the given cap height."""
    units = 0.0
    for ch in text:
        units += SPACE_ADVANCE if ch == " " else ADVANCE
    if text and text[-1] != " ":
        units -= ADVANCE - 4.0
    return units * cap / 7.0


def draw_text(cv, text, x, ybase, cap, rgb, bold=False, align="left"):
    """Draw a line of text. (x, ybase) is the baseline start in
    final-page coordinates; cap is the cap height in final pixels."""
    if align == "center":
        x -= text_width(text, cap) / 2.0
    elif align == "right":
        x -= text_width(text, cap)
    scale = cap / 7.0 * SS
    half = (0.55 if bold else 0.34) * cap / 7.0 * SS
    oy = ybase * SS
    pen = x * SS
    for ch in text:
        if ch == " ":
            pen += SPACE_ADVANCE * scale
            continue
        glyph = FONT.get(ch)
        if glyph is None:
            raise ValueError(f"no glyph for {ch!r}")
        for stroke in glyph:
            _stroke(cv, stroke, scale, pen, oy, half, rgb)
        pen += ADVANCE * scale
    return pen / SS


# ---------------------------------------------------------------- output

def downscale(cv):
    """Box-average the supersampled canvas to the final page size."""
    out = bytearray(PAGE_W * PAGE_H * 3)
    src = cv.px
    rowlen = CW * 3
    for y in range(PAGE_H):
        r0 = (2 * y) * rowlen
        r1 = (2 * y + 1) * rowlen
        o = y * PAGE_W * 3
        for x in range(PAGE_W):
            i0 = r0 + 6 * x
            i1 = r1 + 6 * x
            o3 = o + 3 * x
            out[o3] = (src[i0] + src[i0 + 3] + src[i1] + src[i1 + 3] + 2) // 4
            out[o3 + 1] = (src[i0 + 1] + src[i0 + 4] + src[i1 + 1]
                           + src[i1 + 4] + 2) // 4
            out[o3 + 2] = (src[i0 + 2] + src[i0 + 5] + src[i1 + 2]
                           + src[i1 + 5] + 2) // 4
    return bytes(out)


_BAYER = ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))


def quantize(rgb, colours=256):
    """Median-cut palette over 15-bit colour keys, then map every
    pixel through its key's palette entry with ordered dithering.
    Fully deterministic: every ordering decision is sorted or strict.
    """
    hist = {}
    for i in range(0, PAGE_W * PAGE_H * 3, 3):
        r, g, b = rgb[i], rgb[i + 1], rgb[i + 2]
        key = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)
        entry = hist.get(key)
        if entry is None:
            hist[key] = [1, r, g, b]
        else:
            entry[0] += 1
            entry[1] += r
            entry[2] += g
            entry[3] += b
    boxes = [sorted(hist.items())]
    while len(boxes) < colours:
        pick, best = -1, -1
        for bi, box in enumerate(boxes):
            if len(box) > 1:
                total = sum(e[1][0] for e in box)
                if total > best:
                    best, pick = total, bi
        if pick < 0:
            break
        box = boxes.pop(pick)
        ranges = []
        for shift in (10, 5, 0):
            vals = [(k >> shift) & 31 for k, _ in box]
            ranges.append(max(vals) - min(vals))
        channel = ranges.index(max(ranges))
        shift = (10, 5, 0)[channel]
        box.sort(key=lambda e: ((e[0] >> shift) & 31, e[0]))
        total = sum(e[1][0] for e in box)
        acc, cut = 0, len(box) // 2
        for i, e in enumerate(box):
            acc += e[1][0]
            if acc * 2 >= total:
                cut = i + 1
                break
        cut = max(1, min(len(box) - 1, cut))
        boxes.append(box[:cut])
        boxes.append(box[cut:])
    palette = []
    keymap = {}
    for idx, box in enumerate(boxes):
        tc = sum(e[1][0] for e in box)
        sr = sum(e[1][1] for e in box)
        sg = sum(e[1][2] for e in box)
        sb = sum(e[1][3] for e in box)
        palette.append((sr // tc, sg // tc, sb // tc))
        for k, _ in box:
            keymap[k] = idx
    indices = bytearray(PAGE_W * PAGE_H)
    for y in range(PAGE_H):
        brow = _BAYER[y & 3]
        base = y * PAGE_W
        for x in range(PAGE_W):
            i = (base + x) * 3
            d = brow[x & 3] - 8
            r = min(255, max(0, rgb[i] + d))
            g = min(255, max(0, rgb[i + 1] + d))
            b = min(255, max(0, rgb[i + 2] + d))
            dkey = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)
            if dkey in keymap:
                indices[base + x] = keymap[dkey]
            else:
                # Dithering pushed this pixel across a key boundary the
                # histogram never saw; fall back to its own plain key.
                plain = ((rgb[i] >> 3) << 10) | ((rgb[i + 1] >> 3) << 5) \
                    | (rgb[i + 2] >> 3)
                indices[base + x] = keymap[plain]
    return palette, bytes(indices)


def _chunk(kind, data):
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))


def write_png_indexed(path, palette, indices):
    """Write the final 1024x1024 indexed PNG (filter 0 rows)."""
    plte = bytes(v for rgb in palette for v in rgb)
    raw = bytearray()
    for y in range(PAGE_H):
        raw.append(0)
        raw += indices[y * PAGE_W:(y + 1) * PAGE_W]
    ihdr = struct.pack(">IIBBBBB", PAGE_W, PAGE_H, 8, 3, 0, 0, 0)
    png = (_PNG_SIG + _chunk(b"IHDR", ihdr) + _chunk(b"PLTE", plte)
           + _chunk(b"IDAT", zlib.compress(bytes(raw), 6))
           + _chunk(b"IEND", b""))
    Path(path).write_bytes(png)


# ---------------------------------------------------------------- page

MARGIN = 30
RIGHT = PAGE_W - MARGIN          # 994
COL_W = 309
COL_X = (30, 357, 685)

HERO_HEAD = (
    "SPAIN VOTES OUT SÁNCHEZ",
    "AS RIGHT AND FAR RIGHT",
    "WIN AN ABSOLUTE MAJORITY",
)
HERO_SUB = (
    "PP 134 SEATS, SOCIALISTS 115, VOX 53: TOGETHER PAST THE 176 NEEDED TO GOVERN.",
    "SÁNCHEZ CONCEDES; FEIJOO TO BE PM, VOX IN GOVERNMENT FIRST TIME SINCE FRANCO.",
)

# (kicker, headline lines, sub lines) for the three photographed stories
GRID = (
    ("MYANMAR · SOUTHEAST ASIA",
     ("AIRSTRIKES KILL 70+,", "OPPOSITION GROUPS SAY"),
     ("JUNTA JETS HIT A WEDDING SITE,",
      "A SCHOOL AND HOMES IN STRIKES",
      "SINCE THURSDAY; CHILDREN DIED.")),
    ("RED SEA · JEDDAH PORT",
     ("HOUTHIS CLAIM STRIKES", "ON SAUDI GAS PLANTS"),
     ("CLAIMS UNCONFIRMED BY RIYADH;",
      "COALITION HIT RAS ISA PORT AS",
      "PAKISTAN SENDS TROOPS TO SAUDI.")),
    ("SPACE · TIANGONG",
     ("SHENZHOU-23 HEADS HOME", "BACK FROM TIANGONG"),
     ("CAPSULE CARRIES HOME THE",
      "FIRST PAKISTANI IN ORBIT AND",
      "THE FIRST FROM HONG KONG.")),
)

# (headline, summary line 1, summary line 2) for the briefing band
BRIEFING = (
    ("BLAST BESIDE AFGHAN SCHOOL KILLS 10",
     "SATURDAY'S EXPLOSION IN KUNAR WOUNDS 110,",
     "MOST OF THEM CHILDREN; A DEPOT IS BLAMED."),
    ("UNITY TALKS COLLAPSE IN ISRAEL",
     "EISENKOT BREAKS OFF WITH NETANYAHU AFTER",
     "TWO HOURS; HE HAS UNTIL 6 DECEMBER."),
    ("2,000 MIGRANTS REACH CRETE",
     "WEEKEND SURGE CALLED THE YEAR'S WORST;",
     "TWO BODIES FOUND OFF GAVDOS ISLAND."),
    ("BIGGEST LA QUAKE SINCE 2014",
     "SATURDAY'S 5.0 OFF MANHATTAN BEACH SETS",
     "OFF 100+ AFTERSHOCKS; NO BIG DAMAGE."),
    ("ATTACKS KILL AT LEAST SIX",
     "STRIKES HIT UKRAINE AND RUSSIA AS THE",
     "KREMLIN BLAMES EUROPE OVER TALKS."),
    ("FRANCE EDGE SPRINGBOKS 40-34",
     "TWICKENHAM CLASSIC WINS FRANCE THE",
     "FIRST NATIONS CHAMPIONSHIP TITLE."),
)

BRIEFS = (
    "TAIPEI STAYS WITH THE OPPOSITION · SWISS VOTERS EASE ARMS EXPORT RULES",
    "OPEC+ HOLDS OUTPUT, SETS NO 2027 TARGETS · MIKE LOVE OF THE BEACH BOYS DIES AT 85",
)


def build_page(assets):
    cv = Canvas()

    # Masthead, house style: double rule, name, rule, red date band.
    cv.fill_rect(MARGIN, 22, RIGHT - MARGIN, 3, INK)
    cv.fill_rect(MARGIN, 28, RIGHT - MARGIN, 1, INK)
    draw_text(cv, "THE WORLD IN ONE DAY", PAGE_W / 2, 80, 50, INK,
              bold=True, align="center")
    cv.fill_rect(MARGIN, 90, RIGHT - MARGIN, 2, INK)
    cv.fill_rect(MARGIN, 98, RIGHT - MARGIN, 30, RED)
    draw_text(cv, "LATE EDITION", 44, 119, 10, PAPER, bold=True)
    draw_text(cv, "SUNDAY, 29 NOVEMBER 2026", PAGE_W / 2, 120, 16.5,
              PAPER, bold=True, align="center")
    draw_text(cv, "EST. MMXXVI", RIGHT - 14, 119, 10, PAPER, bold=True,
              align="right")

    # Hero: the Spain election photograph and headline.
    hero = assets["hero"]
    cv.paste(hero[2], hero[0], hero[1], MARGIN, 136)
    cv.frame(MARGIN, 136, RIGHT - MARGIN, 200, INK)
    for i, line in enumerate(HERO_HEAD):
        draw_text(cv, line, MARGIN, 390 + 52 * i, 44, INK, bold=True)
    for i, line in enumerate(HERO_SUB):
        draw_text(cv, line, MARGIN, 520 + 19 * i, 14, INK)
    cv.fill_rect(MARGIN, 552, RIGHT - MARGIN, 1.6, INK)

    # Three photographed stories in a row.
    names = ("myanmar", "redsea", "shenzhou")
    for col, name in enumerate(names):
        img = assets[name]
        x = COL_X[col]
        cv.paste(img[2], img[0], img[1], x, 560)
        cv.frame(x, 560, COL_W, 100, INK)
        kicker, head, sub = GRID[col]
        draw_text(cv, kicker, x, 678, 10.5, RED, bold=True)
        for i, line in enumerate(head):
            draw_text(cv, line, x, 698 + 19 * i, 15.5, INK, bold=True)
        for i, line in enumerate(sub):
            draw_text(cv, line, x, 735 + 15 * i, 11.5, INK)

    # Briefing band: six more stories, two columns of three.
    cv.fill_rect(MARGIN, 776, RIGHT - MARGIN, 1.6, INK)
    draw_text(cv, "ALSO ON 29 NOVEMBER", MARGIN, 794, 13.5, INK, bold=True)
    draw_text(cv, "SIX MORE STORIES", RIGHT, 794, 11, FAINT, bold=True,
              align="right")
    rows_y = (816, 868, 920)
    for n, (head, s1, s2) in enumerate(BRIEFING):
        x = MARGIN if n % 2 == 0 else 521
        yb = rows_y[n // 2]
        draw_text(cv, head, x, yb, 13, INK, bold=True)
        draw_text(cv, s1, x, yb + 17, 11, INK)
        draw_text(cv, s2, x, yb + 32, 11, INK)

    # Bottom strip: four one-line briefs and the colophon.
    cv.fill_rect(MARGIN, 962, RIGHT - MARGIN, 1.6, INK)
    for i, line in enumerate(BRIEFS):
        draw_text(cv, line, PAGE_W / 2, 978 + 15 * i, 10.5, INK,
                  align="center")
    draw_text(cv, "TEN STORIES · ONE DAY · AS REPORTED BY REUTERS, AP, "
                  "BBC, CNN AND XINHUA",
              PAGE_W / 2, 1015, 9, FAINT, align="center")
    return cv


def main():
    root = Path(__file__).resolve().parent
    assets = {}
    for name in ("hero", "myanmar", "redsea", "shenzhou"):
        assets[name] = read_png_rgb(root / "assets" / f"{name}.png")
    cv = build_page(assets)
    rgb = downscale(cv)
    palette, indices = quantize(rgb)
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    write_png_indexed(out_dir / "entry.png", palette, indices)


if __name__ == "__main__":
    main()
