"""Draw original demonstration images and exact class trimaps. No source photos."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUTPUT = Path(__file__).resolve().parents[1] / "public/examples"


def generate(name, size, cat):
    w, h = size
    scale = 3
    canvas_size = (w * scale, h * scale)
    image = Image.new("RGB", canvas_size, "#e9e4d8" if cat else "#d4e4dc")
    foreground = Image.new("L", canvas_size)
    bg = ImageDraw.Draw(image)
    bg.rectangle((0, h * 2, w * scale, h * scale), fill="#c4b6a0" if cat else "#9eae9a")
    silhouette = ImageDraw.Draw(foreground)
    art = ImageDraw.Draw(image)

    def point(x, y):
        return round(x * w * scale), round(y * h * scale)

    def ellipse(x0, y0, x1, y1, color):
        box = (*point(x0, y0), *point(x1, y1))
        silhouette.ellipse(box, fill=255)
        art.ellipse(box, fill=color)

    def polygon(coords, color):
        points = [point(x, y) for x, y in coords]
        silhouette.polygon(points, fill=255)
        art.polygon(points, fill=color)

    fur = "#c38d60" if cat else "#ba8359"
    ellipse(0.30, 0.52, 0.73, 0.89, fur)
    ellipse(0.34, 0.29, 0.67, 0.61, "#d4a579")
    if cat:
        polygon([(0.35, 0.40), (0.35, 0.15), (0.49, 0.35)], fur)
        polygon([(0.52, 0.35), (0.65, 0.16), (0.66, 0.40)], "#9c5938")
        ellipse(0.64, 0.72, 0.84, 0.84, "#9c5938")
    else:
        ellipse(0.27, 0.33, 0.40, 0.55, "#76513d")
        ellipse(0.60, 0.33, 0.73, 0.55, "#76513d")
    ellipse(0.38, 0.73, 0.48, 0.89, "#e8cca6")
    ellipse(0.53, 0.73, 0.63, 0.89, "#e8cca6")
    for x in (0.46, 0.56):
        art.ellipse((*point(x - 0.013, 0.432), *point(x + 0.013, 0.467)), fill="#282729")
    art.ellipse((*point(0.486, 0.49), *point(0.534, 0.525)), fill="#49312b")

    image.resize(size, Image.Resampling.LANCZOS).save(OUTPUT / f"{name}-image.png")
    binary = foreground.resize(size, Image.Resampling.NEAREST)
    inside = binary.filter(ImageFilter.MinFilter(7))
    outside = binary.filter(ImageFilter.MaxFilter(7))
    trimap = Image.new("L", size, 2)
    trimap.paste(3, mask=outside)
    trimap.paste(1, mask=inside)
    assert set(trimap.get_flattened_data()) == {1, 2, 3}
    trimap.save(OUTPUT / f"{name}-trimap.png")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    generate("calico-illustration", (416, 300), True)
    generate("terrier-illustration", (304, 416), False)
