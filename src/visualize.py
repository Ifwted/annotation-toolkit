"""
Draw bounding boxes over images for visual QA of annotations.

Useful for spot-checking annotation work (CVAT/Labelbox exports, or any
format supported by this toolkit) before delivering to a client.
"""

import os
import random

from PIL import Image, ImageDraw, ImageFont

from annotation_model import Dataset

# Deterministic but distinct colors per label
_PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe",
]


def _color_for_label(label: str, dataset: Dataset) -> str:
    idx = dataset.label_id(label)
    return _PALETTE[idx % len(_PALETTE)]


def draw_annotations(dataset: Dataset, images_dir: str, output_dir: str, box_width: int = 3) -> None:
    """
    For each ImageAnnotation in the dataset, open the corresponding image
    from `images_dir`, draw its boxes, and save the result to `output_dir`.
    """
    os.makedirs(output_dir, exist_ok=True)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for image_ann in dataset.images:
        src_path = os.path.join(images_dir, image_ann.filename)
        if not os.path.exists(src_path):
            print(f"  [skip] image not found: {src_path}")
            continue

        img = Image.open(src_path).convert("RGB")
        draw = ImageDraw.Draw(img)

        for box in image_ann.boxes:
            color = _color_for_label(box.label, dataset)
            draw.rectangle(
                [box.x_min, box.y_min, box.x_max, box.y_max],
                outline=color, width=box_width
            )
            text_pos = (box.x_min + 2, max(box.y_min - 14, 0))
            draw.text(text_pos, box.label, fill=color, font=font)

        out_path = os.path.join(output_dir, image_ann.filename)
        img.save(out_path)
        print(f"  [ok] {image_ann.filename} -> {out_path} ({len(image_ann.boxes)} boxes)")


def generate_synthetic_demo(images_dir: str, n_images: int = 5, seed: int = 42):
    """
    Generate simple synthetic images with random colored shapes, for testing
    the toolkit end-to-end without needing a real dataset.
    Returns a Dataset with ground-truth boxes matching the shapes drawn.
    """
    from annotation_model import BoundingBox, ImageAnnotation

    random.seed(seed)
    os.makedirs(images_dir, exist_ok=True)

    labels = ["circle", "square", "triangle"]
    dataset = Dataset(labels=list(labels))
    width, height = 400, 300

    for i in range(n_images):
        img = Image.new("RGB", (width, height), color="#dddddd")
        draw = ImageDraw.Draw(img)
        boxes = []

        n_shapes = random.randint(1, 3)
        for _ in range(n_shapes):
            label = random.choice(labels)
            x0 = random.randint(10, width - 100)
            y0 = random.randint(10, height - 100)
            size = random.randint(40, 80)
            x1, y1 = x0 + size, y0 + size

            fill = random.choice(["#3cb44b", "#4363d8", "#f58231", "#911eb4"])
            if label == "circle":
                draw.ellipse([x0, y0, x1, y1], fill=fill)
            elif label == "square":
                draw.rectangle([x0, y0, x1, y1], fill=fill)
            else:
                draw.polygon([(x0 + size / 2, y0), (x0, y1), (x1, y1)], fill=fill)

            boxes.append(BoundingBox(label, x0, y0, x1, y1))

        filename = f"demo_{i:03d}.jpg"
        img.save(os.path.join(images_dir, filename))
        dataset.images.append(ImageAnnotation(filename, width, height, boxes))

    return dataset
