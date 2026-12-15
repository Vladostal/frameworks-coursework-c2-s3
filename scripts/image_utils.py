#!/usr/bin/env python3
"""Fold1--fold5-only polygon copy-paste and SDXL inpainting, YOLO detection output."""

import csv
import hashlib
import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
FOLDS = {f"fold{i}" for i in range(1, 6)}
OUT = ROOT / "data/synth/images"
FIELDS = ["file", "source_file", "method", "params", "seed"]
METHODS = ("polygon_copy_paste_aug", "sdxl_inpainting")
MIN_EDGE = 0.015
MIN_AREA = 0.001
PROMPT = "Photorealistic road surface, realistic asphalt pothole with visible broken irregular edges and recessed dark gravel interior, natural daylight, same perspective and surface as the surrounding road, no additional objects."
NEGATIVE = "drawing, render, cartoon, rectangle, pasted cutout, watermark, text, car, person, surreal, blurred edges, patch, manhole"


class Reject(Exception):
    def __init__(self, reason, generated=False):
        super().__init__(reason)
        self.generated = generated


@dataclass(frozen=True)
class Source:
    file: Path
    label: Path
    name: str
    fold: str


def membership(row):
    values = [
        str(row.get(k, "")).strip().lower().replace("_", "").replace(" ", "")
        for k in ("fold", "split", "partition", "subset")
        if row.get(k)
    ]
    if any(
        v in ("test", "reserve", "reserved", "holdout", "резерв", "тест")
        for v in values
    ):
        return None
    # Numeric fold is accepted only in the explicit fold column.
    f = str(row.get("fold", "")).strip()
    if f in "12345" and len(f) == 1:
        values.append("fold" + f)
    found = set(values) & FOLDS
    return next(iter(found)) if len(found) == 1 else None


def read_sources(split_file, image_root):
    with split_file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty split manifest")
    namecol = next(
        (
            c
            for c in ("file", "image_path", "image", "path", "filename", "source_file")
            if c in rows[0]
        ),
        None,
    )
    if not namecol:
        raise ValueError(
            "Split manifest must have file/image_path/image/path/filename/source_file"
        )
    forbidden = {Path(r[namecol]).as_posix() for r in rows if not membership(r)}
    forbidden_names = {Path(name).name for name in forbidden}
    group_columns = [
        c
        for c in ("photo", "photo_id", "group", "group_id", "duplicate_group")
        if c in rows[0]
    ]
    forbidden_groups = {
        c: {r.get(c) for r in rows if not membership(r) and r.get(c)}
        for c in group_columns
    }
    seen = set()
    result = []
    for r in rows:
        fold = membership(r)
        name = r[namecol]
        if (
            not fold
            or Path(name).as_posix() in forbidden
            or Path(name).name in forbidden_names
            or any(r.get(c) in forbidden_groups[c] for c in group_columns)
        ):
            continue
        raw = Path(name)
        if any(
            p.lower() in ("test", "reserve", "reserved", "holdout", "резерв", "тест")
            for p in raw.parts
        ):
            raise ValueError(f"Holdout path in allowed fold: {name}")
        if raw.is_absolute():
            path = raw
        else:
            possible = [image_root / raw, ROOT / raw, image_root / "images" / raw]
            path = next((p for p in possible if p.is_file()), possible[0])
        path = path.resolve()
        if any(
            p.lower() in ("test", "reserve", "reserved", "holdout", "резерв", "тест")
            for p in path.parts
        ):
            raise ValueError(f"Holdout file in allowed fold: {name}")
        if path in seen:
            continue
        seen.add(path)
        labelname = next(
            (
                r.get(c)
                for c in ("label", "label_path", "annotation", "annotation_path")
                if r.get(c)
            ),
            None,
        )
        if labelname:
            lp = Path(labelname)
            label = (
                lp
                if lp.is_absolute()
                else next(
                    (p for p in (image_root / lp, ROOT / lp) if p.is_file()),
                    image_root / lp,
                )
            )
        elif path.parent.name == "images":
            label = path.parent.parent / "labels" / (path.stem + ".txt")
        else:
            label = image_root / "labels" / (path.stem + ".txt")
        if any(
            p.lower() in ("test", "reserve", "reserved", "holdout", "резерв", "тест")
            for p in label.resolve().parts
        ):
            raise ValueError(f"Holdout annotation in allowed fold: {name}")
        if not path.is_file() or not label.is_file():
            raise FileNotFoundError(
                f"Missing fold image or annotation: {path}, {label}"
            )
        result.append(Source(path, label, name, fold))
    if len(result) < 2:
        raise ValueError("Need at least two files explicitly assigned to fold1--fold5")
    return result


def check_box(box):
    x1, y1, x2, y2 = box
    if not all(math.isfinite(v) for v in box) or not (
        0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1
    ):
        raise Reject("box_outside_frame_or_invalid")
    if x2 - x1 < MIN_EDGE or y2 - y1 < MIN_EDGE or (x2 - x1) * (y2 - y1) < MIN_AREA:
        raise Reject("box_too_small")


def read_label(path):
    boxes = []
    polygons = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        cls = int(fields[0])
        coords = list(map(float, fields[1:]))
        if cls != 0:
            raise Reject("unexpected_class")
        if len(coords) == 4:
            x, y, w, h = coords
            box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
                raise Reject("polygon_outside_frame_or_invalid")
            points = list(zip(coords[::2], coords[1::2]))
            xs, ys = zip(*points)
            box = (min(xs), min(ys), max(xs), max(ys))
            polygons.append(points)
        else:
            raise Reject("malformed_annotation")
        check_box(box)
        boxes.append(box)
    return boxes, polygons


def load(source):
    try:
        with Image.open(source.file) as im:
            image = im.convert("RGB")
        if min(image.size) < 128:
            raise Reject("source_resolution")
        boxes, polys = read_label(source.label)
        return image, boxes, polys
    except (OSError, ValueError) as e:
        raise Reject("unreadable_source_or_annotation") from e


def box_iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return overlap / max(
        1e-12, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    )


def overlap_fraction(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return overlap / max(
        1e-12, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    )


def patch_from_polygon(image, polygon):
    w, h = image.size
    pts = [(x * w, y * h) for x, y in polygon]
    x1 = max(0, math.floor(min(x for x, y in pts)))
    x2 = min(w, math.ceil(max(x for x, y in pts)) + 1)
    y1 = max(0, math.floor(min(y for x, y in pts)))
    y2 = min(h, math.ceil(max(y for x, y in pts)) + 1)
    patch = image.crop((x1, y1, x2, y2))
    mask = Image.new("L", patch.size)
    ImageDraw.Draw(mask).polygon([(x - x1, y - y1) for x, y in pts], fill=255)
    if np.mean(np.asarray(mask) > 0) < 0.12:
        raise Reject("degenerate_polygon")
    return patch, mask


def copy_paste(base, donor, seed):
    rng = random.Random(seed)
    image, boxes, _ = load(base)
    di, _, polys = load(donor)
    if not polys:
        raise Reject("donor_without_polygon")
    pi = rng.randrange(len(polys))
    patch, mask = patch_from_polygon(di, polys[pi])
    w, h = image.size
    scale = rng.uniform(0.65, 1.1) * w / di.width
    pw, ph = round(patch.width * scale), round(patch.height * scale)
    if min(pw, ph) < 12 or pw > w * 0.38 or ph > h * 0.30:
        raise Reject("paste_size")
    patch = patch.resize((pw, ph), Image.Resampling.LANCZOS)
    mask = mask.resize((pw, ph), Image.Resampling.LANCZOS)
    # Keep pasted objects near the vertical range of annotated road potholes.
    for _ in range(30):
        ycenter = (
            rng.choice([(b[1] + b[3]) / 2 for b in boxes])
            if boxes
            else rng.uniform(0.5, 0.78)
        )
        x = rng.randint(int(0.13 * w), int(0.87 * w) - pw)
        y = int((ycenter + rng.uniform(-0.075, 0.12)) * h - ph / 2)
        if y < max(2, h * 0.2) or y + ph > h - 2:
            continue
        box = (x / w, y / h, (x + pw) / w, (y + ph) / h)
        if any(overlap_fraction(box, b) > 0.02 for b in boxes):
            continue
        break
    else:
        raise Reject("no_nonoverlapping_road_placement")
    check_box(box)
    # Feather the polygon mask, never approximate a bounding box as a polygon.
    alpha = mask.filter(
        ImageFilter.GaussianBlur(radius=min(5.0, max(1.0, min(pw, ph) * 0.055)))
    )
    target = np.asarray(image.crop((x, y, x + pw, y + ph)), dtype=float)
    foreground = np.asarray(patch, dtype=float)
    inside = np.asarray(mask) > 127
    if not inside.any():
        raise Reject("empty_polygon_mask")
    # Reject conspicuous brightness mismatch; adjust slightly to local asphalt.
    delta = float(target.mean() - foreground[inside].mean())
    if np.ptp(target.mean(axis=(0, 1))) > 40 or target.std() > 42:
        raise Reject("unsuitable_road_region")
    if foreground[inside].std() < 9:
        raise Reject("flat_patch")
    if abs(delta) > 55:
        raise Reject("illumination_mismatch")
    patch = Image.fromarray(
        np.clip(
            foreground
            + np.clip(
                target.mean(axis=(0, 1)) - foreground[inside].mean(axis=0), -40, 40
            )
            * 0.70,
            0,
            255,
        ).astype("uint8")
    )
    image.paste(patch, (x, y), alpha)
    boxes = boxes + [box]
    brightness = rng.uniform(0.88, 1.12)
    contrast = rng.uniform(0.90, 1.10)
    image = ImageEnhance.Brightness(image).enhance(brightness)
    image = ImageEnhance.Contrast(image).enhance(contrast)
    flip = rng.random() < 0.5
    if flip:
        image = ImageOps.mirror(image)
        boxes = [(1 - b[2], b[1], 1 - b[0], b[3]) for b in boxes]
    params = dict(
        donor_file=donor.name,
        donor_fold=donor.fold,
        base_fold=base.fold,
        polygon_index=pi,
        scale=scale,
        paste_xy=[x, y],
        patch_wh=[pw, ph],
        brightness=brightness,
        contrast=contrast,
        hflip=flip,
        feather_radius=min(5.0, max(1.0, min(pw, ph) * 0.055)),
    )
    return image, boxes, params


class SDXL:
    def __init__(self, model, device, steps, guidance, strength):
        import torch
        from diffusers import (
            DPMSolverMultistepScheduler,
            StableDiffusionXLInpaintPipeline,
        )

        self.torch = torch
        self.device = device
        self.model = model
        self.steps = steps
        self.guidance = guidance
        self.strength = strength
        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        options = dict(variant="fp16", use_safetensors=True)
        if model == "diffusers/stable-diffusion-xl-1.0-inpainting-0.1":
            options["revision"] = "115134f363124c53c7d878647567d04daf26e41e"
        self.pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            model, torch_dtype=dtype, **options
        ).to(device)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )
        self.pipe.set_progress_bar_config(disable=True)
        with torch.no_grad():
            encoded = self.pipe.encode_prompt(
                prompt=PROMPT, negative_prompt=NEGATIVE, device=torch.device(device)
            )
        self.embeds = dict(
            zip(
                (
                    "prompt_embeds",
                    "negative_prompt_embeds",
                    "pooled_prompt_embeds",
                    "negative_pooled_prompt_embeds",
                ),
                encoded,
            )
        )

    def __call__(self, source, seed):
        im, boxes, polys = load(source)
        if not polys:
            raise Reject("inpainting_requires_polygon")
        rng = random.Random(seed)
        i = rng.randrange(len(polys))
        polygon = polys[i]
        w, h = im.size
        mask = Image.new("L", im.size)
        ImageDraw.Draw(mask).polygon([(x * w, y * h) for x, y in polygon], fill=255)
        # Inpaint within the known pothole region and restore outside pixels.
        if mask.histogram()[255] < w * h * 0.018:
            raise Reject("small_inpainting_mask")
        x1, y1, x2, y2 = mask.getbbox()
        side = min(w, h, max(192, round(1.7 * max(x2 - x1, y2 - y1))))
        left = max(0, min(w - side, (x1 + x2 - side) // 2))
        top = max(0, min(h - side, (y1 + y2 - side) // 2))
        crop = (left, top, left + side, top + side)
        size = (384, 384)
        rgb = im.crop(crop).resize(size, Image.Resampling.LANCZOS)
        m = mask.crop(crop).resize(size, Image.Resampling.NEAREST)
        generator = self.torch.Generator(device="cpu").manual_seed(seed)
        render = (
            self.pipe(
                **self.embeds,
                image=rgb,
                mask_image=m,
                num_inference_steps=self.steps,
                guidance_scale=self.guidance,
                strength=self.strength,
                generator=generator,
                width=size[0],
                height=size[1],
            )
            .images[0]
            .resize((side, side), Image.Resampling.LANCZOS)
        )
        result = im.copy()
        result.paste(render, (left, top))
        inside = np.asarray(mask) > 127
        change = np.mean(
            np.abs(
                np.asarray(result, dtype=float)[inside]
                - np.asarray(im, dtype=float)[inside]
            )
        )
        if not np.isfinite(change) or np.asarray(result)[inside].std() < 5:
            raise Reject("flat_render", generated=True)
        if change < 6:
            raise Reject("inpainting_no_meaningful_change", generated=True)
        if change > 100:
            raise Reject("inpainting_extreme_change", generated=True)
        im2 = Image.composite(result, im, mask.filter(ImageFilter.GaussianBlur(1.2)))
        params = dict(
            crop=crop,
            scheduler="DPMSolverMultistepScheduler",
            model=self.model,
            device=self.device,
            steps=self.steps,
            guidance_scale=self.guidance,
            strength=self.strength,
            prompt=PROMPT,
            negative_prompt=NEGATIVE,
            polygon_index=i,
            base_fold=source.fold,
            inference_size=list(size),
            masked_mean_change=float(change),
        )
        return im2, boxes, params


def dhash(image):
    arr = np.asarray(
        image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16
    )
    return int(
        "".join("1" if x else "0" for x in (arr[:, 1:] > arr[:, :-1]).reshape(-1)), 2
    )


def pixelhash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def thumbnail(image):
    return np.asarray(
        image.convert("L").resize((96, 96), Image.Resampling.LANCZOS), dtype=np.uint8
    )


class ImageIndex:
    def __init__(self):
        self.exact = set()
        self.hashes = []
        self.thumbs = []

    def add(self, image):
        self.exact.add(pixelhash(image))
        for variant in (image, ImageOps.mirror(image)):
            self.hashes.append(dhash(variant))
            self.thumbs.append(thumbnail(variant))

    def reason(self, image):
        if pixelhash(image) in self.exact:
            return "duplicate_exact"
        h = dhash(image)
        thumb = thumbnail(image).astype(np.int16)
        for other, t in zip(self.hashes, self.thumbs):
            if (h ^ other).bit_count() <= 2:
                diff = np.abs(thumb - t.astype(np.int16))
                # dHash alone conflates legitimate localized inpainting with copies.
                if diff.mean() <= 1.5 and np.percentile(diff, 99) <= 7:
                    return "duplicate_perceptual"
        return None


def check_image(im, boxes):
    if not boxes:
        raise Reject("no_boxes")
    for b in boxes:
        check_box(b)
    g = np.asarray(im.convert("L"), dtype=float)
    if not 28 <= g.mean() <= 230:
        raise Reject("exposure")
    # Average absolute first derivative, a conservative blur detector.
    if (
        np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()
    ) / 2 < 1.5:
        raise Reject("blur_or_uniform_image")


def yolo_lines(boxes):
    for x1, y1, x2, y2 in boxes:
        check_box((x1, y1, x2, y2))
        x, y, w, h = [
            round(v, 8) for v in ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        ]
        if x - w / 2 < 0 or x + w / 2 > 1:
            w -= 2e-8
        if y - h / 2 < 0 or y + h / 2 > 1:
            h -= 2e-8
        yield f"0 {x:.8f} {y:.8f} {w:.8f} {h:.8f}"


def review_sample(rows, out, seed):
    picks = random.Random(seed).sample(rows, min(100, len(rows)))
    target = out / "manual_review_100.csv"
    if target.exists():
        with target.open(encoding="utf-8-sig") as f:
            old = list(csv.DictReader(f))
        if any(r.get("review_status") not in ("", "pending") for r in old):
            return
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=FIELDS + ["review_status", "reviewer", "notes"]
        )
        w.writeheader()
        for r in picks:
            w.writerow(dict(r, review_status="pending", reviewer="", notes=""))
    review = out / "review"
    review.mkdir(exist_ok=True)
    html = [
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>Проверка 100 фото</title><style>body{font:16px system-ui;background:#f5f5f5}main{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}article{background:white;padding:8px}img{width:100%}p{overflow-wrap:anywhere}</style><h1>Случайная выборка: ручная проверка</h1><p>Сверьте все рамки с видимыми выбоинами, реалистичность и отсутствие дефектов. Запишите решение в manual_review_100.csv.</p><main>'
    ]
    import html as h

    for r in picks:
        filename = Path(r["file"]).name
        im = Image.open(out / "images" / filename).convert("RGB")
        boxes, _ = read_label(out / "labels" / (Path(filename).stem + ".txt"))
        draw = ImageDraw.Draw(im)
        w, hg = im.size
        for x1, y1, x2, y2 in boxes:
            draw.rectangle(
                (x1 * w, y1 * hg, x2 * w, y2 * hg),
                outline="lime",
                width=max(2, w // 250),
            )
        im.thumbnail((480, 480))
        im.save(review / filename)
        html.append(
            f'<article><img src="{h.escape(filename)}"><p>{h.escape(filename)} · {h.escape(r["method"])}</p></article>'
        )
    (review / "index.html").write_text("".join(html) + "</main>", encoding="utf-8")


def generate(args):
    sources = read_sources(args.splits, args.image_root)
    eligible = []
    donors = []
    source_reject = Counter()
    index = ImageIndex()
    for s in sources:
        try:
            image, boxes, polys = load(s)
            check_image(image, boxes)
            eligible.append(s)
            if polys:
                donors.append(s)
            index.add(image)
        except Reject as e:
            source_reject[str(e)] += 1
    if not donors or len(eligible) < 2:
        raise ValueError("No eligible polygon donors or base images in fold1--fold5")
    quotas = {METHODS[0]: args.copy_paste, METHODS[1]: args.sdxl_count}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    manifest = out / "manifest.csv"
    log = out / "attempts.jsonl"
    report = out / "report.json"
    cfg = {
        "splits": str(args.splits),
        "splits_sha256": hashlib.sha256(args.splits.read_bytes()).hexdigest(),
        "folds": sorted(FOLDS),
        "seed": args.seed,
        "quotas": quotas,
        "min_box_edge": MIN_EDGE,
        "min_box_area": MIN_AREA,
        "image_root": str(args.image_root),
        "sdxl": {
            "model": args.model,
            "device": args.device,
            "steps": args.steps,
            "guidance_scale": args.guidance,
            "strength": args.strength,
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE,
        },
        "duplicate_dhash_distance": 2,
    }
    conf = out / "config.json"
    if conf.exists() and json.loads(conf.read_text()) != cfg:
        raise ValueError("Existing run has a different configuration")
    conf.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
    rows = []
    if manifest.exists():
        with manifest.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    accepted = Counter(r["method"] for r in rows)
    for r in rows:
        with Image.open(out / "images" / Path(r["file"]).name) as im:
            image = im.convert("RGB")
        index.add(image)
    events = (
        [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
        if log.exists()
        else []
    )
    counts = {m: Counter() for m in METHODS}
    rejected = {m: Counter() for m in METHODS}
    seconds = Counter()
    for e in events:
        m = e["method"]
        counts[m]["attempted"] += 1
        counts[m]["generated"] += bool(e["generated"])
        seconds[m] += e["seconds"]
        if e["reason"]:
            rejected[m][e["reason"]] += 1
    error = None
    start = time.monotonic()
    oldwall = (
        json.loads(report.read_text()).get("wall_seconds", 0) if report.exists() else 0
    )

    def checkpoint():
        t = manifest.with_suffix(".tmp")
        with t.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        t.replace(manifest)
        report.write_text(
            json.dumps(
                {
                    "configuration": cfg,
                    "source_eligible": len(eligible),
                    "polygon_donors": len(donors),
                    "source_rejection_reasons": dict(source_reject),
                    "methods": {
                        m: {
                            "attempted": counts[m]["attempted"],
                            "generated": counts[m]["generated"],
                            "accepted": accepted[m],
                            "rejected": sum(rejected[m].values()),
                            "reasons": dict(rejected[m]),
                            "seconds": round(seconds[m], 2),
                        }
                        for m in METHODS
                    },
                    "accepted_total": len(rows),
                    "wall_seconds": round(oldwall + time.monotonic() - start, 2),
                    "complete": all(accepted[m] >= quotas[m] for m in METHODS),
                    "manual_review": "pending",
                    "error": error,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )

    try:
        with log.open("a", encoding="utf-8") as ledger:
            for mi, m in enumerate(METHODS):
                if accepted[m] >= quotas[m]:
                    continue
                generator = (
                    SDXL(
                        args.model,
                        args.device,
                        args.steps,
                        args.guidance,
                        args.strength,
                    )
                    if m == METHODS[1]
                    else None
                )
                while accepted[m] < quotas[m] and counts[m]["attempted"] < max(
                    100, quotas[m] * args.max_attempt_multiplier
                ):
                    n = counts[m]["attempted"]
                    seed = args.seed + mi * 10000000 + n
                    rng = random.Random(seed)
                    t = time.monotonic()
                    generated = False
                    reason = None
                    base = rng.choice(eligible if m == METHODS[0] else donors)
                    try:
                        if generator:
                            image, boxes, params = generator(base, seed)
                            brightness = rng.uniform(0.91, 1.09)
                            contrast = rng.uniform(0.92, 1.08)
                            image = ImageEnhance.Contrast(
                                ImageEnhance.Brightness(image).enhance(brightness)
                            ).enhance(contrast)
                            params.update(brightness=brightness, contrast=contrast)
                        else:
                            donor = rng.choice(donors)
                            if donor.file == base.file:
                                raise Reject("same_base_and_donor")
                            image, boxes, params = copy_paste(base, donor, seed)
                        generated = True
                        check_image(image, boxes)
                        duplicate = index.reason(image)
                        if duplicate:
                            raise Reject(duplicate)
                        filename = f"img_{len(rows) + 1:06d}.jpg"
                        fp = out / "images" / filename
                        lp = out / "labels" / (Path(filename).stem + ".txt")
                        image.save(fp, quality=94, subsampling=0)
                        lp.write_text("\n".join(yolo_lines(boxes)) + "\n")
                        params["base_fold"] = base.fold
                        params["quality_status"] = "automatic_geometry_and_pixel_checks"
                        row = dict(
                            file="images/" + filename,
                            source_file=base.name,
                            method=m,
                            params=json.dumps(
                                params, ensure_ascii=False, separators=(",", ":")
                            ),
                            seed=seed,
                        )
                        rows.append(row)
                        accepted[m] += 1
                        index.add(image)
                    except Reject as e:
                        reason = str(e)
                        rejected[m][reason] += 1
                        generated = generated or e.generated
                    elapsed = time.monotonic() - t
                    counts[m]["attempted"] += 1
                    counts[m]["generated"] += generated
                    seconds[m] += elapsed
                    ledger.write(
                        json.dumps(
                            dict(
                                method=m,
                                seed=seed,
                                source_file=base.name,
                                generated=generated,
                                reason=reason,
                                seconds=elapsed,
                            ),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    ledger.flush()
                    if not reason or n % 25 == 0:
                        checkpoint()
                    if n % 50 == 0:
                        print(m, accepted[m], "/", quotas[m], flush=True)
    except (Exception, KeyboardInterrupt) as e:
        import traceback

        traceback.print_exc()
        error = f"{type(e).__name__}: {e}"
        print(error, flush=True)
    finally:
        checkpoint()
        review_sample(rows, out, args.seed + 100)
    return 0 if all(accepted[m] >= quotas[m] for m in METHODS) else 1


COUNT = 3000
FULL_SPLITS = ROOT / "docs/results/splits/full.csv"
FULL_IMAGES = ROOT / "data/raw/potholes"
TRAIN_SPLITS = ROOT / "docs/results/splits/train.csv"
SYNTHETIC = ROOT / "data/synth/images"
VALIDATION_FOLD = "fold1"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def originals(
    split_path=FULL_SPLITS,
    image_root=FULL_IMAGES,
    train_path=None,
    count=COUNT,
    seed=42,
):
    sources = {source.name: source for source in read_sources(split_path, image_root)}
    metadata = {row["file"]: row for row in rows(split_path) if row["file"] in sources}
    if any(not row.get("group_id") for row in metadata.values()):
        raise ValueError("The split manifest must contain group_id from build_folds")
    validation = [
        source for source in sources.values() if source.fold == VALIDATION_FOLD
    ]
    if not validation:
        raise ValueError(f"No validation sources in {VALIDATION_FOLD}")
    validation_groups = {metadata[source.name]["group_id"] for source in validation}
    candidates = sorted(
        (
            source
            for source in sources.values()
            if source.fold != VALIDATION_FOLD
            and metadata[source.name]["group_id"] not in validation_groups
        ),
        key=lambda source: source.name,
    )
    # Select one file per original, including any mirrored Roboflow variants.
    rng = random.Random(seed)
    rng.shuffle(candidates)
    by_group = {metadata[item.name]["group_id"]: item for item in candidates}
    candidates = list(by_group.values())
    if len(candidates) < count:
        raise ValueError(
            f"Only {len(candidates)} eligible originals for {count} training photos"
        )
    selected = rng.sample(candidates, count)
    if train_path is None:
        return selected, validation
    train_path.parent.mkdir(parents=True, exist_ok=True)
    with train_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["file", "label_path", "fold", "group_id"]
        )
        writer.writeheader()
        for source in sorted(selected, key=lambda source: source.name):
            writer.writerow(
                dict(
                    file=source.name,
                    label_path=source.label.resolve()
                    .relative_to(image_root.resolve())
                    .as_posix(),
                    fold=source.fold,
                    group_id=metadata[source.name]["group_id"],
                )
            )
    return selected, validation


def boxes_from_text(text):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        bounds = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        if (
            cls != 0
            or w <= 0
            or h <= 0
            or not all(math.isfinite(v) and -0.00001 <= v <= 1.00001 for v in bounds)
        ):
            raise ValueError(f"Invalid bounding box: {line}")
        boxes.append(tuple(max(0.0, min(1.0, v)) for v in bounds))
    return boxes


SIZE = 192
STRIDE = 4
GRID = SIZE // STRIDE


def conv(in_channels, out_channels, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            3,
            stride,
            dilation,
            dilation=dilation,
            bias=False,
        ),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
    )


class CenterDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv(3, 16, 2),
            conv(16, 24, 2),
            conv(24, 32),
            conv(32, 32, dilation=2),
            conv(32, 32, dilation=4),
            conv(32, 32, dilation=8),
        )
        self.heat = nn.Conv2d(32, 1, 1)
        self.geometry = nn.Conv2d(32, 4, 1)
        with torch.no_grad():
            self.heat.bias.fill_(-2.2)
            self.geometry.bias[:2].fill_(2.0)

    def forward(self, image):
        features = self.features(image)
        return self.heat(features), self.geometry(features)


def load_examples(paths, encode):
    images, boxes_per_image, heatmaps, geometry, centers = [], [], [], [], []
    axis = np.arange(GRID)
    for path in paths:
        if isinstance(path, tuple):
            image, label = path
        else:
            image = Path(path)
            label = image.parent.parent / "labels" / image.with_suffix(".txt").name
        boxes = []
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            fields = line.split()
            if not fields:
                continue
            if len(fields) == 5:
                boxes.extend(boxes_from_text(line))
                continue
            points = np.asarray(fields[1:], dtype=np.float64)
            if (
                fields[0] != "0"
                or len(points) < 6
                or len(points) % 2
                or not np.all((0 <= points) & (points <= 1))
            ):
                raise ValueError(f"Invalid polygon in {label}")
            points = points.reshape(-1, 2)
            low, high = points.min(axis=0), points.max(axis=0)
            if np.any(high <= low):
                raise ValueError(f"Degenerate polygon in {label}")
            boxes.append((*low, *high))
        boxes_per_image.append(np.asarray(boxes, dtype=np.float32).reshape(-1, 4))
        with Image.open(image) as source:
            pixels = np.array(
                source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            )
        images.append(torch.from_numpy(pixels).permute(2, 0, 1))
        if not encode:
            continue
        heat = np.zeros((1, GRID, GRID), dtype=np.float32)
        target = np.zeros((4, GRID, GRID), dtype=np.float32)
        area = np.zeros((GRID, GRID), dtype=np.float32)
        for left, top, right, bottom in boxes:
            x, y = (left + right) * GRID / 2, (top + bottom) * GRID / 2
            i, j = int(x), int(y)
            width, height = (right - left) * GRID, (bottom - top) * GRID
            sigma = max(0.65, min(width, height) / 5)
            gaussian = np.exp(
                -((axis[None, :] - i) ** 2 + (axis[:, None] - j) ** 2) / (2 * sigma**2)
            )
            np.maximum(heat[0], gaussian, out=heat[0])
            if width * height > area[j, i]:
                area[j, i] = width * height
                target[:, j, i] = np.log(width), np.log(height), x - i, y - j
        heatmaps.append(torch.from_numpy(heat))
        geometry.append(torch.from_numpy(target))
        centers.append(torch.from_numpy(area > 0))
    views = torch.stack(images)
    if not encode:
        return views, boxes_per_image
    return TensorDataset(
        views, torch.stack(heatmaps), torch.stack(geometry), torch.stack(centers)
    )


def objective(logits, prediction, heat, target, center):
    probability = logits.sigmoid().clamp(1e-5, 1 - 1e-5)
    positive = heat.eq(1)
    focal = -(
        positive * (1 - probability).square() * probability.log()
        + (~positive)
        * (1 - heat).pow(4)
        * probability.square()
        * (1 - probability).log()
    )
    count = center.sum().clamp(min=1)
    size = F.smooth_l1_loss(prediction[:, :2], target[:, :2], reduction="none")
    offset = F.smooth_l1_loss(
        prediction[:, 2:].sigmoid(), target[:, 2:], reduction="none"
    )
    return (focal.sum() + ((size + offset) * center[:, None]).sum()) / count


def iou(box, others):
    low = np.maximum(box[:2], others[:, :2])
    high = np.minimum(box[2:], others[:, 2:])
    overlap = np.maximum(0, high - low).prod(axis=1)
    areas = (others[:, 2:] - others[:, :2]).prod(axis=1)
    return overlap / np.maximum((box[2:] - box[:2]).prod() + areas - overlap, 1e-10)


def decode(logits, geometry):
    heat = logits.sigmoid()
    heat = (heat * heat.eq(F.max_pool2d(heat, 3, 1, 1))).flatten(1)
    scores, indices = heat.topk(60, dim=1)
    detections = []
    for image, cells in enumerate(indices):
        y, x = cells // GRID, cells % GRID
        params = geometry[image, :, y, x].T
        centers = torch.stack((x, y), dim=1) + params[:, 2:].sigmoid()
        half_size = params[:, :2].clamp(-5, np.log(GRID * 2)).exp() / 2
        boxes = (
            (torch.cat((centers - half_size, centers + half_size), dim=1) / GRID)
            .clamp(0, 1)
            .numpy()
        )
        chosen = []
        for candidate in np.flatnonzero(scores[image].numpy() > 0.001):
            if not chosen or not (iou(boxes[candidate], boxes[chosen]) > 0.5).any():
                chosen.append(candidate)
        detections.append((scores[image].numpy()[chosen], boxes[chosen]))
    return detections


def average_precision(predictions, truth, threshold):
    ranked = [
        (float(score), image, box)
        for image, (scores, boxes) in enumerate(predictions)
        for score, box in zip(scores, boxes)
    ]
    ranked.sort(key=lambda item: -item[0])
    matches = [np.zeros(len(boxes), dtype=bool) for boxes in truth]
    true_positive = []
    for _, image, box in ranked:
        available = np.flatnonzero(~matches[image])
        overlap = iou(box, truth[image][available])
        success = len(overlap) > 0 and overlap.max() >= threshold
        if success:
            matches[image][available[overlap.argmax()]] = True
        true_positive.append(success)
    if not true_positive:
        return 0.0
    tp = np.cumsum(true_positive)
    recall = tp / sum(len(boxes) for boxes in truth)
    precision = tp / np.arange(1, len(tp) + 1)
    return float(
        np.mean(
            [
                precision[recall >= level].max(initial=0.0)
                for level in np.linspace(0, 1, 101)
            ]
        )
    )
