"""
CVAT "Images" XML format <-> internal Dataset model.

Reference: CVAT exports one <image> element per image, each containing
<box> children with label + xtl/ytl/xbr/ybr (top-left / bottom-right) attributes.
"""

import xml.etree.ElementTree as ET

from annotation_model import BoundingBox, Dataset, ImageAnnotation


def load_cvat_xml(path: str) -> Dataset:
    tree = ET.parse(path)
    root = tree.getroot()

    dataset = Dataset()
    for image_el in root.findall("image"):
        filename = image_el.get("name")
        width = int(image_el.get("width"))
        height = int(image_el.get("height"))

        boxes = []
        for box_el in image_el.findall("box"):
            label = box_el.get("label")
            dataset.label_id(label)  # register label
            boxes.append(BoundingBox(
                label=label,
                x_min=float(box_el.get("xtl")),
                y_min=float(box_el.get("ytl")),
                x_max=float(box_el.get("xbr")),
                y_max=float(box_el.get("ybr")),
            ))

        dataset.images.append(ImageAnnotation(filename, width, height, boxes))

    return dataset


def save_cvat_xml(dataset: Dataset, path: str) -> None:
    root = ET.Element("annotations")

    for idx, image in enumerate(dataset.images):
        image_el = ET.SubElement(root, "image", {
            "id": str(idx),
            "name": image.filename,
            "width": str(image.width),
            "height": str(image.height),
        })
        for box in image.boxes:
            ET.SubElement(image_el, "box", {
                "label": box.label,
                "xtl": f"{box.x_min:.2f}",
                "ytl": f"{box.y_min:.2f}",
                "xbr": f"{box.x_max:.2f}",
                "ybr": f"{box.y_max:.2f}",
            })

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
