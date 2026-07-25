"""
YOLO txt format <-> internal Dataset model.

Reference: YOLO stores one .txt file per image, with one line per box:
    class_id  x_center_norm  y_center_norm  width_norm  height_norm
All coordinates are normalized to [0, 1] relative to image width/height.
A separate classes.txt (or data.yaml) lists label names in class-id order.

Since YOLO .txt files don't carry image dimensions, `load_yolo_dir` requires
a dict of {filename: (width, height)} to convert normalized -> absolute coords.
"""

import os

from annotation_model import BoundingBox, Dataset, ImageAnnotation


def load_yolo_dir(labels_dir: str, classes_file: str, image_sizes: dict) -> Dataset:
    """
    image_sizes: {image_filename_without_ext: (width, height)}
    """
    dataset = Dataset()
    with open(classes_file) as f:
        dataset.labels = [line.strip() for line in f if line.strip()]

    for txt_file in sorted(os.listdir(labels_dir)):
        if not txt_file.endswith(".txt"):
            continue
        stem = txt_file[:-4]
        if stem not in image_sizes:
            continue
        width, height = image_sizes[stem]

        boxes = []
        with open(os.path.join(labels_dir, txt_file)) as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                class_id, xc, yc, w, h = int(parts[0]), *map(float, parts[1:5])
                label = dataset.labels[class_id]
                box_w, box_h = w * width, h * height
                x_center, y_center = xc * width, yc * height
                boxes.append(BoundingBox(
                    label=label,
                    x_min=x_center - box_w / 2,
                    y_min=y_center - box_h / 2,
                    x_max=x_center + box_w / 2,
                    y_max=y_center + box_h / 2,
                ))

        image_ext = _guess_ext(stem, image_sizes)
        dataset.images.append(ImageAnnotation(f"{stem}{image_ext}", width, height, boxes))

    return dataset


def _guess_ext(stem, image_sizes):
    # image_sizes only carries dimensions, not extensions; default to .jpg.
    return ".jpg"


def save_yolo_dir(dataset: Dataset, labels_dir: str, classes_file: str) -> None:
    os.makedirs(labels_dir, exist_ok=True)

    with open(classes_file, "w") as f:
        for label in dataset.labels:
            f.write(f"{label}\n")

    for image in dataset.images:
        stem = os.path.splitext(image.filename)[0]
        out_path = os.path.join(labels_dir, f"{stem}.txt")
        with open(out_path, "w") as f:
            for box in image.boxes:
                class_id = dataset.label_id(box.label)
                x_center = (box.x_min + box.x_max) / 2 / image.width
                y_center = (box.y_min + box.y_max) / 2 / image.height
                w = box.width / image.width
                h = box.height / image.height
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
