"""Generate 12 original, silent portrait motion studies. No external assets."""

import csv
import json
import os
from datetime import datetime, timezone
from hashlib import sha256
from math import cos, sin, tau
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

WIDTH, HEIGHT, FPS, SECONDS = 360, 640, 20, 6
DEST = Path(__file__).resolve().parents[1] / os.getenv("MEDIA_ROOT", "media")
THEMES = [
    ("Orbite", "Système", ["Lunes de cuivre", "Nuit opaline", "Fragments solaires"]),
    ("Relief", "Horizon", ["Hautes terres", "Le col pourpre", "Lagune"]),
    ("Onde", "Courbe", ["Interférence", "Écho boréal", "Marée lente"]),
    ("Éclat", "Rosace", ["Iris de verre", "Aster", "Prisme"]),
]
SWATCHES = [
    ((19, 16, 58), (200, 66, 83), (255, 213, 148)),
    ((9, 24, 62), (65, 102, 224), (102, 250, 243)),
    ((25, 11, 53), (173, 55, 210), (255, 176, 127)),
]


def mix(a, b, amount):
    return tuple(round(x + (y - x) * amount) for x, y in zip(a, b))


def point(x, y, radius):
    return x - radius, y - radius, x + radius, y + radius


def background(index, seed):
    dark, mid, light = SWATCHES[index]
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    distance = np.sqrt(((x - 176) / WIDTH) ** 2 + ((y - 300) / HEIGHT) ** 2)
    amount = np.clip(0.67 - distance, 0, 1)[:, :, None]
    grid = np.array(dark) + amount * (np.array(mid) - dark)
    rng = np.random.default_rng(seed)
    image = Image.fromarray(np.uint8(np.clip(grid + rng.normal(0, 1.5, (HEIGHT, WIDTH, 1)), 0, 255)))
    draw = ImageDraw.Draw(image)
    for _ in range(200):
        x, y = rng.integers([WIDTH, HEIGHT])
        draw.point((x, y), fill=mix(dark, light, rng.random() * 0.9))
    return image


def frame(base, kind, variant, t):
    image = base.copy()
    draw = ImageDraw.Draw(image)
    dark, mid, light = SWATCHES[variant]
    if kind < 2:
        for radius in range(75, 0, -1):
            draw.ellipse(
                point(180, 250 if kind else 320, radius), fill=mix(mid, light, 1 - (radius / 75) ** 2)
            )
    if kind == 0:
        for i in range(8):
            radius = 89 + i * 18
            angle = t * (1 + i % 3) + i * 1.5
            tilt = 0.2 + 0.4 * sin(t + i / 5) + variant

            def coords(a):
                x, y = radius * cos(a), radius * 0.65 * sin(a)
                return (180 + x * cos(tilt) - y * sin(tilt), 320 + x * sin(tilt) + y * cos(tilt))

            draw.line([coords(k * tau / 128) for k in range(129)], mix(dark, mid, 0.75))
            for j in range(22, -1, -1):
                draw.ellipse(
                    point(*coords(angle - j / 40), 1 + (1 - j / 22) * (i % 4 + 2)),
                    fill=mix(light, mid, j / 22),
                )
    elif kind == 1:
        for i in range(25):
            path = [
                (
                    x,
                    280
                    + 14 * i
                    + 37 * sin(x / 82 + t + 0.24 * i)
                    + 12 * cos(x / 25 - t + i / 2)
                    - 30 * cos(x / 115 + t + variant),
                )
                for x in range(-2, WIDTH + 5, 3)
            ]
            draw.polygon(path + [(WIDTH, HEIGHT), (0, HEIGHT)], mix(mid, dark, min(1, i / 18)))
            draw.line(path, mix(light, dark, i / 26), 2)
    elif kind == 2:
        for i in range(76):
            k = i / 75
            draw.line(
                [
                    (
                        x,
                        205
                        + 230 * k
                        + 73 * sin(x / 77 + t + 4 * k)
                        + 62 * cos(x / 42 - t * (1 + variant) + 3 * k),
                    )
                    for x in range(-2, WIDTH + 4, 4)
                ],
                mix(light, mid, k),
                2,
            )
    else:
        for i in range(36):
            k = i / 36
            path = []
            for j in range(181):
                angle = j * tau / 180
                r = 30 + k * 95 + (16 + 20 * k) * cos((5 + variant) * angle + t + 6 * k)
                path.append((180 + r * cos(angle), 320 + r * sin(angle)))
            draw.line(path, mix(mid, light, k), 2)
    return image


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    if (DEST / "catalog.csv").exists():
        raise FileExistsError(
            "Catalogue existant conservé. Choisir un autre MEDIA_ROOT pour la génération."
        )
    rows = []
    for kind, (theme, family, titles) in enumerate(THEMES):
        for variant, title in enumerate(titles):
            idx = kind * 3 + variant
            stem = f"motion-{idx + 1:02}"
            path = DEST / (stem + ".webm")
            cover = DEST / (stem + ".jpg")
            if not path.exists():
                base = background(variant, idx)
                tmp = path.with_suffix(".part.webm")
                writer = ffmpeg.write_frames(
                    str(tmp),
                    (WIDTH, HEIGHT),
                    fps=FPS,
                    codec="libvpx-vp9",
                    macro_block_size=1,
                    bitrate="440k",
                    output_params=[
                        "-deadline",
                        "realtime",
                        "-cpu-used",
                        "8",
                        "-threads",
                        "2",
                        "-row-mt",
                        "1",
                        "-g",
                        str(FPS),
                    ],
                )
                writer.send(None)
                try:
                    for i in range(FPS * SECONDS):
                        scene = frame(base, kind, variant, tau * i / (FPS * SECONDS))
                        if i == 0:
                            scene.save(cover, quality=92)
                        writer.send(scene.tobytes())
                finally:
                    writer.close()
                tmp.rename(path)
            count, duration = ffmpeg.count_frames_and_secs(str(path))
            if not cover.exists() or count != FPS * SECONDS or abs(duration - SECONDS) > 0.1:
                raise ValueError(f"Fichier incomplet {path.name}, relancer dans un dossier média vierge.")
            rows.append(
                dict(
                    id=stem,
                    title=title,
                    description="Animation originale générée localement · " + theme,
                    category_paths=json.dumps([[theme, family, title]], ensure_ascii=False),
                    duration_ms=round(duration * 1000),
                    storage_key=path.name,
                    thumbnail_key=cover.name,
                    source_url="local:scripts/media.py",
                    author="RecLab AI",
                    license_name="Création locale",
                    license_url="local:scripts/media.py",
                    attribution="Études de mouvement · RecLab AI",
                    rights_verified_at=datetime.now(timezone.utc).isoformat(),
                    approved="yes",
                    sha256=sha256(path.read_bytes()).hexdigest(),
                )
            )
            print(path.name, count, duration, flush=True)
    with (DEST / "catalog.csv").open("x", encoding="utf-8", newline="") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    main()
