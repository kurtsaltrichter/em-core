"""Generate PWA app icons (no external assets).

Renders a simple, recognizable mark: a dark rounded-square "app tile" with a
white checklist glyph (three lines, the top one checked). Produces the 192 and
512 PNGs the manifest references, plus an apple-touch-icon. Re-run after tweaks:

    python3 scripts/make_icons.py
"""
from PIL import Image, ImageDraw

INK = (15, 23, 42)        # slate-900 background
WHITE = (255, 255, 255)
CHECK = (251, 191, 36)    # amber-400 accent for the checked line's tick


def rounded_tile(size: int) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    radius = int(size * 0.225)  # iOS-style squircle-ish corner
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=INK)

    # Checklist: three rows. Each row = a small box + a line.
    margin = size * 0.26
    row_gap = size * 0.16
    box = size * 0.085
    line_x0 = margin + box * 1.9
    line_x1 = size - margin
    stroke = max(2, int(size * 0.022))

    for i in range(3):
        y = margin + i * row_gap + box / 2
        # checkbox outline
        bx0, by0 = margin, y - box / 2
        bx1, by1 = margin + box, y + box / 2
        d.rounded_rectangle([bx0, by0, bx1, by1], radius=box * 0.25,
                            outline=WHITE, width=stroke)
        if i == 0:
            # tick mark in the first box
            d.line([(bx0 + box * 0.22, y),
                    (bx0 + box * 0.45, y + box * 0.28),
                    (bx1 - box * 0.18, by0 + box * 0.2)],
                   fill=CHECK, width=stroke, joint="curve")
        # the item line
        d.rounded_rectangle([line_x0, y - stroke, line_x1, y + stroke],
                            radius=stroke, fill=WHITE)
    return img


def main() -> None:
    for size in (192, 512):
        rounded_tile(size).save(f"public/icons/icon-{size}.png")
    # Apple touch icon: opaque background, no transparency around the tile.
    apple = Image.new("RGBA", (180, 180), INK)
    apple.alpha_composite(rounded_tile(180))
    apple.convert("RGB").save("public/icons/apple-touch-icon.png")
    print("Wrote icon-192.png, icon-512.png, apple-touch-icon.png")


if __name__ == "__main__":
    main()
