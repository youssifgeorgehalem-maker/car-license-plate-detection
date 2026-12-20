
import os
import cv2
import json
import numpy as np
import xml.etree.ElementTree as ET


def load_image(image_path):
    """
    Canonical raw loader for the whole project.

    Returns a uint8 BGR image. Every other stage must obtain images
    through this function (or load_grayscale below); no stage reloads
    files its own way.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    return image


def load_grayscale(image_path, resize=None):
    """
    Canonical grayscale loader: BGR -> grayscale, fixed to uint8 0-255.

    resize: optional (width, height) applied with INTER_AREA shrinking
    (or INTER_LINEAR enlarging). Returns a 2D uint8 array.
    """

    gray = cv2.cvtColor(load_image(image_path), cv2.COLOR_BGR2GRAY)

    gray = np.clip(gray, 0, 255).astype(np.uint8)

    if resize is not None:
        width, height = resize
        interp = cv2.INTER_AREA if width < gray.shape[1] else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (width, height), interpolation=interp)

    return gray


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


def add_controlled_noise(image, noise_type="gaussian", level=0.05, seed=42):
    """
    Apply controlled noise to an image with a fixed random seed.

    Supported noise_type: 'gaussian', 'salt_and_pepper', 'speckle', 'poisson'.
    """
    rng = np.random.default_rng(seed)
    img = image.astype(np.float64)

    if noise_type == "gaussian":
        sigma = level * 255.0
        noisy = img + rng.normal(0.0, sigma, img.shape)
    elif noise_type == "salt_and_pepper":
        noisy = img.copy()
        prob = level
        rand_vals = rng.random(img.shape[:2])
        noisy[rand_vals < (prob / 2.0)] = 0.0
        noisy[rand_vals > 1.0 - (prob / 2.0)] = 255.0
    elif noise_type == "speckle":
        noisy = img + img * rng.normal(0.0, level, img.shape)
    elif noise_type == "poisson":
        scale = max(1.0, 255.0 * (1.0 - level))
        noisy = rng.poisson(np.clip(img, 0, 255) / 255.0 * scale) / scale * 255.0
    else:
        raise ValueError(f"Unsupported noise type: {noise_type}")

    return np.clip(noisy, 0, 255).astype(np.uint8)
