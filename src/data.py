
import os
import cv2
import json
import xml.etree.ElementTree as ET


def load_image(image_path):
    """Load an image using OpenCV."""

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    return image


def load_annotation(xml_path):
    """
    Load license plate bounding boxes from a Pascal VOC XML file.

    Returns boxes in zero-based, half-open format:
    (xmin, ymin, xmax, ymax)
    """

    root = ET.parse(xml_path).getroot()

    boxes = []

    for obj in root.findall("object"):
        box = obj.find("bndbox")

        xmin = int(box.find("xmin").text) - 1
        ymin = int(box.find("ymin").text) - 1
        xmax = int(box.find("xmax").text)
        ymax = int(box.find("ymax").text)

        boxes.append((xmin, ymin, xmax, ymax))

    return boxes


def load_dataset_split(split_path):
    """Load development and test image filenames."""

    with open(split_path, "r") as file:
        split_data = json.load(file)

    return split_data["development"], split_data["test"]


def get_sample(image_name, images_dir, annotations_dir):
    """Load one image and its corresponding annotations."""

    image_path = os.path.join(images_dir, image_name)

    xml_name = os.path.splitext(image_name)[0] + ".xml"
    xml_path = os.path.join(annotations_dir, xml_name)

    image = load_image(image_path)
    boxes = load_annotation(xml_path)

    return {
        "image_name": image_name,
        "image": image,
        "boxes": boxes
    }


def get_dataset_records(image_names, images_dir, annotations_dir):
    """Load multiple images and their ground-truth boxes."""

    records = []

    for image_name in image_names:
        record = get_sample(
            image_name,
            images_dir,
            annotations_dir
        )

        records.append(record)

    return records
