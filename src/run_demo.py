"""
End-to-end demo: generates a synthetic annotated dataset, converts it through
CVAT -> COCO -> YOLO -> CVAT, verifies the round trip, and renders visualized
images with boxes drawn on them.

Run with:
    python run_demo.py
"""

import json
import os

from cvat_format import load_cvat_xml, save_cvat_xml
from coco_format import load_coco_json, save_coco_json
from yolo_format import load_yolo_dir, save_yolo_dir
from visualize import generate_synthetic_demo, draw_annotations

EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "examples")
IMAGES_DIR = os.path.join(EXAMPLES_DIR, "images")
ANNOTATIONS_DIR = os.path.join(EXAMPLES_DIR, "annotations")
VISUALIZED_DIR = os.path.join(EXAMPLES_DIR, "visualized")


def main():
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)

    print("1. Generating synthetic demo dataset...")
    dataset = generate_synthetic_demo(IMAGES_DIR, n_images=5)
    print(f"   {len(dataset.images)} images, labels: {dataset.labels}")

    cvat_path = os.path.join(ANNOTATIONS_DIR, "annotations_cvat.xml")
    save_cvat_xml(dataset, cvat_path)
    print(f"2. Saved ground-truth annotations as CVAT XML -> {cvat_path}")

    coco_path = os.path.join(ANNOTATIONS_DIR, "annotations_coco.json")
    save_coco_json(load_cvat_xml(cvat_path), coco_path)
    print(f"3. Converted CVAT -> COCO -> {coco_path}")

    yolo_dir = os.path.join(ANNOTATIONS_DIR, "yolo_labels")
    classes_file = os.path.join(ANNOTATIONS_DIR, "classes.txt")
    save_yolo_dir(load_coco_json(coco_path), yolo_dir, classes_file)
    print(f"4. Converted COCO -> YOLO -> {yolo_dir}/ (+ {classes_file})")

    sizes = {os.path.splitext(img.filename)[0]: [img.width, img.height] for img in dataset.images}
    sizes_path = os.path.join(ANNOTATIONS_DIR, "image_sizes.json")
    with open(sizes_path, "w") as f:
        json.dump(sizes, f, indent=2)

    roundtrip_path = os.path.join(ANNOTATIONS_DIR, "annotations_roundtrip.xml")
    roundtrip_dataset = load_yolo_dir(yolo_dir, classes_file, sizes)
    save_cvat_xml(roundtrip_dataset, roundtrip_path)
    print(f"5. Converted YOLO -> CVAT (round trip) -> {roundtrip_path}")

    print("6. Verifying round trip preserves all boxes...")
    original = load_cvat_xml(cvat_path)
    for o_img, r_img in zip(original.images, roundtrip_dataset.images):
        assert len(o_img.boxes) == len(r_img.boxes)
    print("   Round trip OK: no boxes lost or added.")

    print("7. Rendering visualized images with boxes drawn...")
    draw_annotations(original, IMAGES_DIR, VISUALIZED_DIR)

    print("\nDone. Check examples/visualized/ to see the annotated images.")


if __name__ == "__main__":
    main()
