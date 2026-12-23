"""Перенос ям по контуру и заполнение выделенной области."""

import json
import math
import random
import time
from collections import Counter
from io import BytesIO

import cv2
import numpy as np
from common import new_folder
from generation import Journal
from image_utils import (
    METHODS,
    ImageIndex,
    Reject,
    check_box,
    local_device,
    original_selection,
    parse_label,
    read_label,
    read_sources,
)
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

FIELDS = ["file", "source_file", "method", "params", "seed"]
PROMPT = (
    "Photorealistic road surface, realistic asphalt pothole with visible broken "
    "irregular edges and recessed dark gravel interior, natural daylight, same "
    "perspective and surface as the surrounding road, no additional objects."
)
NEGATIVE = (
    "drawing, render, cartoon, rectangle, pasted cutout, watermark, text, car, "
    "person, surreal, blurred edges, patch, manhole"
)


def annotated_boxes(path):
    """Читает рамки и запоминает номера тех, что построены по контурам."""
    boxes, contours = [], []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        bounds, points = parse_label(line, strict=False)
        if points:
            contours.append(len(boxes))
        boxes.extend(bounds)
    return boxes, contours


def load(source):
    """Открывает кадр с разметкой и проверяет его размер."""
    try:
        with Image.open(source.file) as im:
            image = im.convert("RGB")
        if min(image.size) < 128:
            raise Reject("source_resolution")
        boxes, polys = read_label(source.label)
        return image, boxes, polys
    except (OSError, ValueError) as e:
        raise Reject("unreadable_source_or_annotation") from e


def overlap_fraction(a, b):
    """Считает долю меньшей рамки внутри большей."""
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return overlap / max(
        1e-12, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    )


def patch_from_polygon(image, polygon):
    """Вырезает яму по контуру и строит маску вставки."""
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


def check_placement(image, params):
    """Сравнивает положение, яркость и резкость вставки с дорогой."""
    width, height = image.size
    x, y = params["paste_xy"]
    w, h = params["patch_wh"]
    if params["hflip"]:
        x = width - x - w
    if y + h > 0.86 * height or x < 0.17 * width or x + w > 0.83 * width:
        raise Reject("placement_near_road_edge")
    if h > w * 1.05 or min(w, h) < 22 or w > 0.32 * width:
        raise Reject("patch_proportions")

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    patch = gray[y : y + h, x : x + w]
    if not 42 < patch.mean() < 195 or not 8 < patch.std() < 50:
        raise Reject("local_contrast_or_exposure")

    # Сравниваем перепады яркости внутри вставки и в полосе вокруг неё.
    detail = np.abs(np.diff(gray, axis=1))
    border = detail[y - 18 : y + h + 18, x - 18 : x + w + 18].copy()
    border[18:-18, 18:-18] = np.nan
    texture = np.nanmean(border)
    if texture < 1.8 or detail[y : y + h, x : x + w].mean() > 5 * texture:
        raise Reject("inconsistent_texture")


def adjust_light(image, brightness, contrast):
    """Меняет яркость и контраст снимка."""
    image = ImageEnhance.Brightness(image).enhance(brightness)
    return ImageEnhance.Contrast(image).enhance(contrast)


def check_background(image, params):
    """Отсекает слишком пёстрые, тёмные и светлые места до вставки."""
    x, y = params["paste_xy"]
    w, h = params["patch_wh"]
    if y + h / 2 < 0.36 * image.height:
        raise Reject("high_placement")
    area = np.asarray(image.crop((x - 14, y - 14, x + w + 14, y + h + 14)))
    gray = cv2.cvtColor(area, cv2.COLOR_RGB2GRAY)
    if not 65 <= gray.mean() <= 185 or gray.std() > 22:
        raise Reject("background_contrast")
    if np.ptp(area.mean(axis=(0, 1))) > 29:
        raise Reject("background_color")


def copy_paste(base, donor, seed, polygon_index=None, centered=False):
    """Переносит одну яму на другой кадр и обновляет рамки."""
    rng = random.Random(seed)
    image, boxes, _ = load(base)
    di, _, polys = load(donor)
    if not polys:
        raise Reject("donor_without_polygon")
    pi = rng.randrange(len(polys)) if polygon_index is None else polygon_index
    patch, mask = patch_from_polygon(di, polys[pi])
    w, h = image.size
    low, high = 0.65, 1.1
    if centered:
        low = max(low, 25 / min(patch.size))
        high = min(high, 190 / patch.width, 180 / patch.height)
        if low > high:
            raise Reject("paste_size")
    scale = rng.uniform(low, high) * w / di.width
    pw, ph = round(patch.width * scale), round(patch.height * scale)
    if min(pw, ph) < 12 or pw > w * 0.38 or ph > h * 0.30:
        raise Reject("paste_size")
    patch = patch.resize((pw, ph), Image.Resampling.LANCZOS)
    mask = mask.resize((pw, ph), Image.Resampling.LANCZOS)
    # Ищем свободное место на высоте других ям.
    for _ in range(30):
        ycenter = (
            rng.choice([(b[1] + b[3]) / 2 for b in boxes])
            if boxes
            else rng.uniform(0.5, 0.78)
        )
        x = rng.randint(int(0.13 * w), int(0.87 * w) - pw)
        y = int((ycenter + rng.uniform(-0.075, 0.12)) * h - ph / 2)
        if centered:
            if not 0.28 <= (x + pw / 2) / w <= 0.72:
                continue
            if (y + ph / 2) / h < 0.425 or y + ph > h * 0.85:
                continue
        if y < max(2, h * 0.2) or y + ph > h - 2:
            continue
        box = (x / w, y / h, (x + pw) / w, (y + ph) / h)
        if any(overlap_fraction(box, b) > 0.02 for b in boxes):
            continue
        break
    else:
        raise Reject("no_nonoverlapping_road_placement")
    check_box(box)
    if centered:
        check_background(image, {"paste_xy": (x, y), "patch_wh": (pw, ph)})
    # Смягчаем края вставки.
    alpha = mask.filter(
        ImageFilter.GaussianBlur(radius=min(5.0, max(1.0, min(pw, ph) * 0.055)))
    )
    target = np.asarray(image.crop((x, y, x + pw, y + ph)), dtype=float)
    foreground = np.asarray(patch, dtype=float)
    inside = np.asarray(mask) > 127
    if not inside.any():
        raise Reject("empty_polygon_mask")
    # Сверяем яркость вставки и асфальта.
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
            + np.clip(target.mean(axis=(0, 1)) - foreground[inside].mean(axis=0), -40, 40)
            * 0.70,
            0,
            255,
        ).astype("uint8")
    )
    if centered:
        # Плавно сводим прозрачность к нулю на границе вырезки.
        yy, xx = np.indices((ph, pw))
        border = np.minimum(np.minimum(xx, pw - 1 - xx), np.minimum(yy, ph - 1 - yy))
        fade = np.clip(border / max(3, min(pw, ph) * 0.09), 0, 1)
        alpha = Image.fromarray((np.asarray(alpha) * fade).astype("uint8"))
    image = image.copy()
    image.paste(patch, (x, y), alpha)
    boxes = boxes + [box]
    brightness = rng.uniform(0.88, 1.12)
    contrast = rng.uniform(0.90, 1.10)
    image = adjust_light(image, brightness, contrast)
    flip = rng.random() < 0.5
    if flip:
        image = ImageOps.mirror(image)
        boxes = [(1 - b[2], b[1], 1 - b[0], b[3]) for b in boxes]
    params = {
        "centered": centered,
        "donor_file": donor.name,
        "donor_fold": donor.fold,
        "base_fold": base.fold,
        "polygon_index": pi,
        "scale": scale,
        "paste_xy": [x, y],
        "patch_wh": [pw, ph],
        "brightness": brightness,
        "contrast": contrast,
        "hflip": flip,
        "feather_radius": min(5.0, max(1.0, min(pw, ph) * 0.055)),
    }
    return image, boxes, params


def match_light(original, generated, mask):
    """Подгоняет тени внутри ямы под яркость исходного асфальта."""
    inside = np.asarray(mask) > 127
    light = np.asarray(generated.convert("L"), dtype=np.float32)
    blurred = original.convert("L").filter(ImageFilter.GaussianBlur(2))
    road = np.asarray(blurred, dtype=np.float32)
    contrast = max(8, light[inside].std())
    signal = np.clip((light - light[inside].mean()) / contrast, -2, 2)
    shift = np.clip(road[inside].std(), 12, 30) * signal - 10
    offset = np.clip(shift + road[inside].mean() - road, -48, 32) * 0.55
    edge = mask.filter(ImageFilter.GaussianBlur(2))
    offset *= np.asarray(edge, dtype=np.float32) / 255 * inside
    rgb = np.asarray(original, dtype=np.float32) + offset[:, :, None]
    result = Image.fromarray(np.clip(rgb, 0, 255).astype("uint8"))
    return result, float(np.abs(offset[inside]).mean())


def reframe(image, boxes, seed):
    """Обрезает свободные края и пересчитывает координаты всех рамок."""
    rng = random.Random(seed + 8100)
    width, height = image.size
    xs, ys, ends_x, ends_y = zip(*boxes)
    left = min(int(width * min(xs)), rng.randint(10, 48))
    top = min(int(height * min(ys)), rng.randint(10, 48))
    right = width - min(int(width * (1 - max(ends_x))), rng.randint(10, 48))
    bottom = height - min(int(height * (1 - max(ends_y))), rng.randint(10, 48))
    crop = (left, top, right, bottom)
    result = image.crop(crop).resize(image.size, Image.Resampling.LANCZOS)
    updated = [
        (
            (x1 * width - left) / (right - left),
            (y1 * height - top) / (bottom - top),
            (x2 * width - left) / (right - left),
            (y2 * height - top) / (bottom - top),
        )
        for x1, y1, x2, y2 in boxes
    ]
    return result, updated, crop


class SDXL:
    """Заполняет участок дороги моделью Stable Diffusion XL."""

    def __init__(self, model, device, steps, guidance, strength):
        """Загружает модель для заполнения участка снимка."""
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
        options = {"variant": "fp16", "use_safetensors": True}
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
        """Меняет поверхность ямы внутри выбранного контура."""
        im, boxes, polys = load(source)
        if not polys:
            raise Reject("inpainting_requires_polygon")
        rng = random.Random(seed)
        i = rng.randrange(len(polys))
        polygon = polys[i]
        w, h = im.size
        mask = Image.new("L", im.size)
        ImageDraw.Draw(mask).polygon([(x * w, y * h) for x, y in polygon], fill=255)
        # Меняем только область внутри контура.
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
        filled = Image.composite(result, im, mask.filter(ImageFilter.GaussianBlur(1.2)))
        toned, delta = match_light(im, filled, mask)
        image, boxes, frame = reframe(toned, boxes, seed)
        params = {
            "crop": crop,
            "scheduler": "DPMSolverMultistepScheduler",
            "model": self.model,
            "device": self.device,
            "steps": self.steps,
            "guidance_scale": self.guidance,
            "strength": self.strength,
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE,
            "polygon_index": i,
            "base_fold": source.fold,
            "inference_size": list(size),
            "masked_mean_change": float(change),
            "mean_abs_luma_delta": delta,
            "tone_mapping": "masked_luminance_0.55",
            "reframe": frame,
        }
        return image, boxes, params


def check_image(im, boxes):
    """Проверяет границы рамок, яркость и резкость фото."""
    if not boxes:
        raise Reject("no_boxes")
    for b in boxes:
        check_box(b)
    g = np.asarray(im.convert("L"), dtype=float)
    if not 28 <= g.mean() <= 230:
        raise Reject("exposure")
    # Малая разница соседних пикселей указывает на размытость.
    if (np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()) / 2 < 1.5:
        raise Reject("blur_or_uniform_image")


def yolo_lines(boxes):
    """Записывает класс, центр, ширину и высоту каждой рамки."""
    for x1, y1, x2, y2 in boxes:
        check_box((x1, y1, x2, y2))
        x, y, w, h = [round(v, 8) for v in ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)]
        if x - w / 2 < 0 or x + w / 2 > 1:
            w -= 2e-8
        if y - h / 2 < 0 or y + h / 2 > 1:
            h -= 2e-8
        yield f"0 {x:.8f} {y:.8f} {w:.8f} {h:.8f}"


def source_pool(index):
    """Находит пригодные фоны и снимки с контурами ям."""
    eligible, donors = [], []
    rejected = Counter()
    for source in read_sources(original_selection()):
        try:
            image, boxes, polygons = load(source)
            check_image(image, boxes)
            index.add(image)
            eligible.append(source)
            if polygons:
                donors.append(source)
        except Reject as reason:
            rejected[str(reason)] += 1
    if not donors or len(eligible) < 2:
        raise ValueError("Недостаточно исходных фото с контурами")
    return eligible, donors, rejected


def create_image(base, donors, generator, seed, rng):
    """Создаёт новый кадр и подбирает его яркость и контраст."""
    if generator is None:
        donor = rng.choice(donors)
        if donor.file == base.file:
            raise Reject("same_base_and_donor")
        return copy_paste(base, donor, seed, centered=True)
    image, boxes, params = generator(base, seed)
    brightness = rng.uniform(0.91, 1.09)
    contrast = rng.uniform(0.92, 1.08)
    image = adjust_light(image, brightness, contrast)
    params.update(brightness=brightness, contrast=contrast)
    return image, boxes, params


def save_image(journal, index, base, seed, method, image, boxes, params, slot=None):
    """Записывает кадр, его рамки и параметры обработки."""
    name = f"img_{slot or len(journal.rows) + 1:06d}"
    path = journal.folder / "images" / (name + ".jpg")
    labels = journal.folder / "labels" / (name + ".txt")
    lines = list(yolo_lines(boxes))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=94, subsampling=0)
    with Image.open(buffer) as saved:
        if method == METHODS[0]:
            check_placement(saved, params)
            with Image.open(base.file) as source:
                check_background(source.convert("RGB"), params)
        check_image(saved, boxes)
        duplicate = index.reason(saved)
        if duplicate:
            raise Reject(duplicate)
        index.add(saved)
    path.write_bytes(buffer.getvalue())
    labels.write_text("\n".join(lines) + "\n")
    params["base_fold"] = base.fold
    return {
        "file": "images/" + path.name,
        "source_file": base.name,
        "method": method,
        "params": json.dumps(params, ensure_ascii=False),
        "seed": seed,
    }


class Diversity:
    """Ограничивает повтор фона и вырезанного контура."""

    MAX_PER_CONTOUR = 30

    def __init__(self):
        """Считает только принятые вставки."""
        self.backgrounds = Counter()
        self.contours = Counter()

    def check(self, name, params):
        """Разрешает до трёх вставок на фон и до 30 на контур."""
        if self.backgrounds[name] >= 3:
            raise Reject("background_limit")
        if (
            self.contours[params["donor_file"], params["polygon_index"]]
            >= self.MAX_PER_CONTOUR
        ):
            raise Reject("contour_limit")

    def add(self, name, params):
        """Учитывает фото после всех проверок."""
        self.backgrounds[name] += 1
        self.contours[params["donor_file"], params["polygon_index"]] += 1


def generate(args):
    """Собирает два набора фотографий и протокол отбора."""
    index = ImageIndex()
    eligible, donors, rejected = source_pool(index)
    diversity = Diversity()
    folder = new_folder("images")
    (folder / "images").mkdir()
    (folder / "labels").mkdir()
    quotas = dict(zip(METHODS, [args.copy_paste, args.sdxl_count]))
    settings = dict(
        vars(args), source_rejections=rejected, prompt=PROMPT, negative=NEGATIVE
    )
    journal = Journal(folder, "manifest.csv", FIELDS, quotas, settings)
    try:
        for number, (method, quota) in enumerate(quotas.items()):
            generator = None
            if method == METHODS[1] and quota:
                generator = SDXL(
                    args.model, args.device, args.steps, args.guidance, args.strength
                )
            for attempt in range(max(100, quota * args.max_attempt_multiplier)):
                if journal.accepted[method] >= quota:
                    break
                seed = args.seed + number * 10000000 + attempt
                rng = random.Random(seed)
                base = rng.choice(donors if generator else eligible)
                start = time.monotonic()
                generated, reason, row = False, None, None
                try:
                    image, boxes, params = create_image(base, donors, generator, seed, rng)
                    generated = True
                    if method == METHODS[0]:
                        diversity.check(base.name, params)
                    row = save_image(
                        journal, index, base, seed, method, image, boxes, params
                    )
                    if method == METHODS[0]:
                        diversity.add(base.name, params)
                except Reject as error:
                    reason = str(error)
                    generated = generated or error.generated
                elapsed = time.monotonic() - start
                journal.record(method, seed, base.name, generated, reason, row, elapsed)
                if attempt % 50 == 0:
                    journal.save()
            if journal.accepted[method] < quota:
                raise RuntimeError(f"Недостаточно готовых фото для {method}")
    finally:
        journal.finish()
    return folder


def image_features(frames, model, device):
    """Получает по 2048 признаков сети Inception для каждого снимка."""
    import torch

    batches = []
    with torch.inference_mode():
        for start in range(0, len(frames), 16):
            batch = []
            for frame in frames[start : start + 16]:
                with Image.open(frame) as image:
                    pixels = np.array(image.convert("RGB"))
                tensor = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
                resized = torch.nn.functional.interpolate(
                    tensor[None], size=(299, 299), mode="bilinear", align_corners=False
                )
                batch.append(resized)
            features = model(torch.cat(batch).to(device))[0]
            batches.append(features.flatten(1).cpu().numpy())
    return np.concatenate(batches).astype(float)


def frechet_distance(first, second):
    """Считает расстояние Фреше по средним и ковариациям признаков."""
    from scipy.linalg import sqrtm

    delta = first.mean(axis=0) - second.mean(axis=0)
    left = np.cov(first, rowvar=False)
    right = np.cov(second, rowvar=False)
    root = sqrtm(left @ right)
    if not np.isfinite(root).all() or np.max(np.abs(root.diagonal().imag)) > 1e-3:
        raise ArithmeticError("Не удалось вычислить корень из матрицы ковариаций")
    distance = delta @ delta + np.trace(left + right - 2 * root.real)
    return float(distance)


def feature_distance(originals, synthetic):
    """Сравнивает исходные и новые фото по признакам сети Inception."""
    from pytorch_fid.inception import InceptionV3

    device = local_device()
    model = InceptionV3(resize_input=False).eval().to(device)
    real = image_features(originals, model, device)
    added = image_features(synthetic, model, device)
    return frechet_distance(real, added)


def image_projection(originals, synthetic, seed):
    """Размещает по 100 снимков из каждой группы на плоскости методом t-SNE."""
    from image_utils import manual_archive, manual_images
    from pytorch_fid.inception import InceptionV3
    from sklearn.manifold import TSNE

    rng = random.Random(seed)
    real = rng.sample(sorted(originals), 100)
    added = rng.sample(sorted(synthetic), 100)
    with manual_archive() as archive:
        manual = [BytesIO(archive.read(p.as_posix())) for p in manual_images(archive)]
    if len(manual) != 100:
        raise ValueError("Ожидалось 100 снимков с ручной разметкой")
    device = local_device()
    model = InceptionV3(resize_input=False).eval().to(device)
    features = image_features(real + manual + added, model, device)
    return TSNE(perplexity=30, random_state=seed, n_jobs=1).fit_transform(features)
