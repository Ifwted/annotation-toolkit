"""
Command-line tool to convert bounding-box annotations between
CVAT XML, COCO JSON, and YOLO txt formats.

Usage:
    python convert.py --from cvat --to coco --input annotations.xml --output annotations.json
    python convert.py --from coco --to yolo --input annotations.json --output-dir yolo_labels/ --classes-file classes.txt
    python convert.py --from yolo --to cvat --input yolo_labels/ --classes-file classes.txt --image-sizes sizes.json --output annotations.xml

Run `python convert.py --help` for all options.
"""

import argparse
import json
import sys

from cvat_format import load_cvat_xml, save_cvat_xml
from coco_format import load_coco_json, save_coco_json
from yolo_format import load_yolo_dir, save_yolo_dir


def load_dataset(fmt, args):
    if fmt == "cvat":
        return load_cvat_xml(args.input)
    if fmt == "coco":
        return load_coco_json(args.input)
    if fmt == "yolo":
        if not args.classes_file or not args.image_sizes:
            sys.exit("--classes-file and --image-sizes are required when reading YOLO format")
        with open(args.image_sizes) as f:
            image_sizes = json.load(f)
        return load_yolo_dir(args.input, args.classes_file, image_sizes)
    sys.exit(f"Unknown source format: {fmt}")


def save_dataset(fmt, dataset, args):
    if fmt == "cvat":
        save_cvat_xml(dataset, args.output)
        print(f"Wrote CVAT XML to {args.output}")
    elif fmt == "coco":
        save_coco_json(dataset, args.output)
        print(f"Wrote COCO JSON to {args.output}")
    elif fmt == "yolo":
        if not args.output_dir or not args.classes_file:
            sys.exit("--output-dir and --classes-file are required when writing YOLO format")
        save_yolo_dir(dataset, args.output_dir, args.classes_file)
        print(f"Wrote YOLO labels to {args.output_dir} and classes to {args.classes_file}")
    else:
        sys.exit(f"Unknown target format: {fmt}")


def main():
    parser = argparse.ArgumentParser(description="Convert bounding-box annotations between formats.")
    parser.add_argument("--from", dest="from_fmt", required=True, choices=["cvat", "coco", "yolo"])
    parser.add_argument("--to", dest="to_fmt", required=True, choices=["cvat", "coco", "yolo"])
    parser.add_argument("--input", required=True, help="Input file (CVAT/COCO) or directory (YOLO labels)")
    parser.add_argument("--output", help="Output file path (for cvat/coco targets)")
    parser.add_argument("--output-dir", help="Output directory (for yolo target)")
    parser.add_argument("--classes-file", help="classes.txt path (required for yolo source/target)")
    parser.add_argument("--image-sizes", help="JSON file mapping {image_stem: [width, height]} (required for yolo source)")
    args = parser.parse_args()

    dataset = load_dataset(args.from_fmt, args)
    print(f"Loaded {len(dataset.images)} images, {len(dataset.labels)} labels from {args.from_fmt} format")

    save_dataset(args.to_fmt, dataset, args)


if __name__ == "__main__":
    main()
