"""
COCO JSON format <-> internal Dataset model.

Reference: COCO stores images, categories, and annotations as separate
top-level lists linked by numeric IDs. Boxes are stored as
[x_min, y_min, width, height] (not x_max/y_max).
"""

import json

from annotation_model import BoundingBox, Dataset, ImageAnnotation


def load_coco_json(path: str) -> Dataset:
    with open(path) as f:
        data = json.load(f)

    dataset = Dataset()
    category_by_id = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
    for name in category_by_id.values():
        dataset.label_id(name)

    image_by_id = {}
    for img in data.get("images", []):
        ann = ImageAnnotation(img["file_name"], img["width"], img["height"])
        image_by_id[img["id"]] = ann
        dataset.images.append(ann)

    for ann in data.get("annotations", []):
        img = image_by_id[ann["image_id"]]
        label = category_by_id[ann["category_id"]]
        x, y, w, h = ann["bbox"]
        img.boxes.append(BoundingBox(label, x, y, x + w, y + h))

    return dataset


def save_coco_json(dataset: Dataset, path: str) -> None:
    categories = [{"id": i, "name": label} for i, label in enumerate(dataset.labels)]

    images = []
    annotations = []
    ann_id = 1
    for img_id, image in enumerate(dataset.images):
        images.append({
            "id": img_id,
            "file_name": image.filename,
            "width": image.width,
            "height": image.height,
        })
        for box in image.boxes:
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": dataset.label_id(box.label),
                "bbox": [box.x_min, box.y_min, box.width, box.height],
                "area": box.width * box.height,
                "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    with open(path, "w") as f:
        json.dump(coco, f, indent=2)
