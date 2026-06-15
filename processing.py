from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

import cv2
import numpy as np


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
INDEX_ORDER = [
    "a",
    "b",
    "L",
    "a_over_b",
    "a_over_l",
    "cci",
    "C",
    "fraction_C_lt_25",
    "h",
    "cirg",
    "hue_redness",
    "normalized_red",
    "r_minus_g",
    "nr_minus_ng",
    "r_over_g",
    "exg",
    "exr",
    "srex",
    "trex",
    "ndi",
]

LOWER_THR = np.array([10, 0, 0], dtype=np.uint8)
UPPER_THR = np.array([255, 131, 131], dtype=np.uint8)


@dataclass(frozen=True)
class ProcessedImage:
    name: str
    image_data_url: str
    mask_data_url: str
    indices_mean: dict[str, float | None]
    indices_median: dict[str, float | None]

    def to_json(self) -> dict[str, Any]:
        chroma = self.indices_median.get("C")
        cirg = self.indices_median.get("cirg")
        b_value = self.indices_median.get("b")
        return {
            "name": self.name,
            "imageDataUrl": self.image_data_url,
            "maskDataUrl": self.mask_data_url,
            "indicesMean": self.indices_mean,
            "indicesMedian": self.indices_median,
            "primary": {
                "chroma": chroma,
                "cirg": cirg,
                "b": b_value,
            },
        }


def is_supported_image(filename: str) -> bool:
    suffix = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
    return suffix in SUPPORTED_IMAGE_EXTENSIONS


def clean_zip_member_name(filename: str) -> str:
    path = PurePosixPath(filename.replace("\\", "/"))
    safe_parts = [
        part
        for part in path.parts
        if part not in {"", ".", ".."} and not part.startswith("__MACOSX")
    ]
    return "/".join(safe_parts) if safe_parts else path.name


def process_image_bytes(data: bytes, display_name: str) -> ProcessedImage:
    image_array = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("не удалось прочитать изображение")

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    mask = create_plant_mask_from_lab(lab)
    if not np.any(mask > 0):
        raise ValueError("маска растения пуста")

    mean_indices, median_indices = calculate_indices(img, mask, lab=lab)

    return ProcessedImage(
        name=display_name,
        image_data_url=encode_image_data_url(
            resize_for_display(img), extension=".jpg"
        ),
        mask_data_url=encode_image_data_url(resize_for_display(mask), extension=".png"),
        indices_mean=mean_indices,
        indices_median=median_indices,
    )


def create_plant_mask(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    return create_plant_mask_from_lab(lab)


def create_plant_mask_from_lab(lab: np.ndarray) -> np.ndarray:
    selected_range = cv2.inRange(lab, LOWER_THR, UPPER_THR)
    mask = cv2.bitwise_not(selected_range)
    mask = remove_small_foreground_objects(mask, min_size=1000)
    return mask


def remove_small_foreground_objects(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Match PlantCV pcv.fill: remove white connected components below min_size."""
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    components, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=4
    )
    keep_labels = stats[:, cv2.CC_STAT_AREA] >= min_size
    keep_labels[0] = False
    return np.where(keep_labels[labels], 255, 0).astype(np.uint8)


def calculate_indices(
    img: np.ndarray, mask: np.ndarray, lab: np.ndarray | None = None
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    plant_mask = mask > 0

    if lab is None:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0].astype(np.float32)
    a_channel = lab[:, :, 1].astype(np.float32)
    b_channel = lab[:, :, 2].astype(np.float32)

    plant_pixels_l = l_channel[plant_mask] * (100.0 / 255.0)
    plant_pixels_a = a_channel[plant_mask] - 128.0
    plant_pixels_b = b_channel[plant_mask] - 128.0

    valid_mask = (
        (plant_pixels_l != 0) | (plant_pixels_a != 0) | (plant_pixels_b != 0)
    )
    plant_pixels_l = plant_pixels_l[valid_mask]
    plant_pixels_a = plant_pixels_a[valid_mask]
    plant_pixels_b = plant_pixels_b[valid_mask]

    r = img[:, :, 2].astype(np.float32)[plant_mask]
    g = img[:, :, 1].astype(np.float32)[plant_mask]
    b = img[:, :, 0].astype(np.float32)[plant_mask]

    if plant_pixels_l.size == 0 or r.size == 0:
        raise ValueError("в маске нет валидных пикселей")

    eps = 1e-10
    c_values = np.sqrt(plant_pixels_a**2 + plant_pixels_b**2)
    hue_angle = np.degrees(np.arctan2(plant_pixels_b, plant_pixels_a))
    cirg_values = (180 - hue_angle) / (plant_pixels_l + c_values + eps)
    hue_redness = 1 - np.abs(hue_angle) / 180.0

    normalized_red = r / (r + g + b + eps)
    normalized_green = g / (r + g + b + eps)

    metrics = {
        "a": plant_pixels_a,
        "b": plant_pixels_b,
        "L": plant_pixels_l,
        "a_over_b": plant_pixels_a / (plant_pixels_b + eps),
        "a_over_l": plant_pixels_a / (plant_pixels_l + eps),
        "cci": 1000 * plant_pixels_a / (plant_pixels_l * plant_pixels_b + eps),
        "C": c_values,
        "fraction_C_lt_25": np.array([np.sum(c_values < 25) / len(c_values)]),
        "h": hue_angle,
        "cirg": cirg_values,
        "hue_redness": hue_redness,
        "normalized_red": normalized_red,
        "r_minus_g": r - g,
        "nr_minus_ng": normalized_red - normalized_green,
        "r_over_g": r / (g + eps),
        "exg": 2 * g - r - b,
        "exr": 2 * r - g - b,
        "srex": r - g - b,
        "trex": 2 * r - g - b,
        "ndi": (g - r) / (g + r + eps),
    }

    mean_indices = {key: safe_stat(np.mean(values)) for key, values in metrics.items()}
    median_indices = {
        key: safe_stat(np.median(values)) for key, values in metrics.items()
    }
    return mean_indices, median_indices


def safe_stat(value: np.generic | float) -> float | None:
    native_value = float(value)
    if np.isfinite(native_value):
        return native_value
    return None


def resize_for_display(img: np.ndarray, max_side: int = 900) -> np.ndarray:
    height, width = img.shape[:2]
    largest_side = max(height, width)
    if largest_side <= max_side:
        return img

    scale = max_side / largest_side
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def encode_image_data_url(img: np.ndarray, extension: str = ".png") -> str:
    params = []
    media_type = "image/png"
    if extension == ".jpg":
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
        media_type = "image/jpeg"
    ok, buffer = cv2.imencode(extension, img, params)
    if not ok:
        raise ValueError("не удалось подготовить изображение для отображения")
    encoded = base64.b64encode(buffer).decode("ascii")
    return f"data:{media_type};base64,{encoded}"
