"""
Common in-memory representation for bounding box annotations.

All format converters (CVAT, COCO, YOLO) read into this shared model and
write out from it, so adding a new format only requires one importer and
one exporter.
"""

from dataclasses import dataclass, field


@dataclass
class BoundingBox:
    """A single bounding box annotation, in absolute pixel coordinates."""
    label: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min


@dataclass
class ImageAnnotation:
    """All bounding boxes for a single image."""
    filename: str
    width: int
    height: int
    boxes: list = field(default_factory=list)  # list[BoundingBox]


@dataclass
class Dataset:
    """A full annotated dataset: a list of image annotations + the set of class labels."""
    images: list = field(default_factory=list)  # list[ImageAnnotation]
    labels: list = field(default_factory=list)  # list[str], ordered (index = class id for YOLO/COCO)

    def label_id(self, label: str) -> int:
        if label not in self.labels:
            self.labels.append(label)
        return self.labels.index(label)
