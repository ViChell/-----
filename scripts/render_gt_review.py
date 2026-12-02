"""Render the held-out ground truth for visual checking.

Writes numbered boxes (line number in the label file and box size in source pixels) to
examples/gt_review/:
- pexels_<n>.jpg: contact sheets of the top-down clip, six frames per sheet at quarter scale;
- mixkit_far_<frame>.jpg: 2.7x crop of the distant part of the road for every far-clip frame;
- mixkit_full_<frame>.jpg: the whole far-clip frame at reduced scale (first, middle, last).
The same views were used to review the pre-labels.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "gt_review"


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def boxes(path, width, height):
    result = []
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            p = line.split()
            if p:
                x, y, w, h = float(p[1]) * width, float(p[2]) * height, float(p[3]) * width, float(p[4]) * height
                result.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return result


def view(image, items, region, scale, text_size):
    x1, y1, x2, y2 = region
    crop = image.crop(region).resize((int((x2 - x1) * scale), int((y2 - y1) * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(crop)
    f = font(text_size)
    for number, (a, b, c, d) in enumerate(items, 1):
        if c < x1 or a > x2 or d < y1 or b > y2:
            continue
        r = ((a - x1) * scale, (b - y1) * scale, (c - x1) * scale, (d - y1) * scale)
        draw.rectangle(r, outline=(0, 255, 0), width=2)
        label_y = r[1] - text_size - 2 if r[1] > text_size + 4 else r[3] + 2
        draw.text((r[0], label_y), f"{number}:{c - a:.0f}x{d - b:.0f}", fill=(255, 255, 0), font=f)
    return crop


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = sorted((ROOT / "evaluation" / "frames_1fps").glob("eval_*.jpg"))
    for sheet_index in range(0, len(frames), 6):
        tiles = []
        for path in frames[sheet_index:sheet_index + 6]:
            with Image.open(path) as image:
                image = image.convert("RGB")
                items = boxes(ROOT / "evaluation" / "labels_gt" / f"{path.stem}.txt", *image.size)
                tile = view(image, items, (0, 0, *image.size), 0.25, 18)
            ImageDraw.Draw(tile).rectangle((0, 0, 170, 24), fill=(0, 0, 0))
            ImageDraw.Draw(tile).text((4, 2), f"{path.stem} n={len(items)}", fill=(255, 255, 255), font=font(18))
            tiles.append(tile)
        w, h = tiles[0].size
        sheet = Image.new("RGB", (3 * w + 12, 2 * h + 6), "white")
        for k, tile in enumerate(tiles):
            sheet.paste(tile, ((k % 3) * (w + 6), (k // 3) * (h + 6)))
        sheet.save(OUT / f"pexels_{sheet_index // 6 + 1}.jpg", quality=80)

    far = sorted((ROOT / "evaluation" / "far_clip" / "frames_1fps").glob("far_*.jpg"))
    for index, path in enumerate(far):
        with Image.open(path) as image:
            image = image.convert("RGB")
            items = boxes(ROOT / "evaluation" / "far_clip" / "labels_gt" / f"{path.stem}.txt", *image.size)
            view(image, items, (1760, 240, 2440, 700), 2.7, 14).save(OUT / f"mixkit_far_{path.stem[-4:]}.jpg", quality=82)
            if index in (0, len(far) // 2, len(far) - 1):
                view(image, items, (0, 0, *image.size), 0.5, 16).save(OUT / f"mixkit_full_{path.stem[-4:]}.jpg", quality=80)
    print(f"Saved review images to {OUT}")


if __name__ == "__main__":
    main()
