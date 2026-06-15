import unittest

import cv2
import numpy as np

from processing import (
    ProcessedImage,
    calculate_indices,
    is_supported_image,
    remove_small_foreground_objects,
)

EPS = 1e-10


class ProcessingTest(unittest.TestCase):

    def test_only_png_is_supported_as_image_input(self):
        self.assertTrue(is_supported_image("salad.png"))
        self.assertTrue(is_supported_image("nested/SALAD.PNG"))
        self.assertFalse(is_supported_image("salad.jpg"))
        self.assertFalse(is_supported_image("salad.jpeg"))

    def test_calculate_indices_matches_colab_formulas(self):
        img = np.array(
            [
                [[20, 80, 120], [30, 95, 150], [40, 110, 180]],
                [[50, 125, 210], [60, 140, 230], [70, 155, 250]],
                [[80, 170, 200], [90, 185, 170], [100, 200, 140]],
            ],
            dtype=np.uint8,
        )
        mask = np.array(
            [
                [255, 255, 0],
                [255, 255, 255],
                [0, 255, 255],
            ],
            dtype=np.uint8,
        )

        mean_indices, median_indices = calculate_indices(img, mask)
        expected_mean, expected_median = colab_reference_indices(img, mask)

        self.assertEqual(set(mean_indices), set(expected_mean))
        self.assertEqual(set(median_indices), set(expected_median))

        for key in expected_mean:
            self.assertAlmostEqual(mean_indices[key], expected_mean[key], places=6)
            self.assertAlmostEqual(
                median_indices[key], expected_median[key], places=6
            )

    def test_remove_small_foreground_objects_matches_pcv_fill_semantics(self):
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[0:2, 0:2] = 255
        mask[3:8, 3:8] = 255

        filtered = remove_small_foreground_objects(mask, min_size=5)

        self.assertEqual(int(np.sum(filtered[0:2, 0:2] > 0)), 0)
        self.assertEqual(int(np.sum(filtered[3:8, 3:8] > 0)), 25)

    def test_primary_display_values_use_medians(self):
        image = ProcessedImage(
            name="salad.png",
            image_data_url="data:image/png;base64,image",
            mask_data_url="data:image/png;base64,mask",
            indices_mean={"C": 10.0, "cirg": 20.0, "b": 30.0},
            indices_median={"C": 11.0, "cirg": 21.0, "b": 31.0},
        )

        payload = image.to_json()

        self.assertEqual(
            payload["primary"], {"chroma": 11.0, "cirg": 21.0, "b": 31.0}
        )

def colab_reference_indices(img, mask):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    plant_mask = mask > 0

    plant_pixels_l = lab[:, :, 0].astype(np.float32)[plant_mask] * (100.0 / 255.0)
    plant_pixels_a = lab[:, :, 1].astype(np.float32)[plant_mask] - 128.0
    plant_pixels_b = lab[:, :, 2].astype(np.float32)[plant_mask] - 128.0

    valid_mask = (
        (plant_pixels_l != 0) | (plant_pixels_a != 0) | (plant_pixels_b != 0)
    )
    plant_pixels_l = plant_pixels_l[valid_mask]
    plant_pixels_a = plant_pixels_a[valid_mask]
    plant_pixels_b = plant_pixels_b[valid_mask]

    r = cv2.extractChannel(img, 2).astype(np.float32)[plant_mask]
    g = cv2.extractChannel(img, 1).astype(np.float32)[plant_mask]
    b = cv2.extractChannel(img, 0).astype(np.float32)[plant_mask]

    c = np.sqrt(plant_pixels_a**2 + plant_pixels_b**2)
    hue_angle = np.degrees(np.arctan2(plant_pixels_b, plant_pixels_a))
    cirg_vals = (180 - hue_angle) / (plant_pixels_l + c + EPS)
    hue_redness = 1 - np.abs(hue_angle) / 180.0
    nr = r / (r + g + b + EPS)
    ng = g / (r + g + b + EPS)

    metrics = {
        "a": plant_pixels_a,
        "b": plant_pixels_b,
        "L": plant_pixels_l,
        "a_over_b": plant_pixels_a / (plant_pixels_b + EPS),
        "a_over_l": plant_pixels_a / (plant_pixels_l + EPS),
        "cci": 1000 * plant_pixels_a / (plant_pixels_l * plant_pixels_b + EPS),
        "C": c,
        "fraction_C_lt_25": np.array([np.sum(c < 25) / len(c)]),
        "h": hue_angle,
        "cirg": cirg_vals,
        "hue_redness": hue_redness,
        "normalized_red": nr,
        "r_minus_g": r - g,
        "nr_minus_ng": nr - ng,
        "r_over_g": r / (g + EPS),
        "exg": 2 * g - r - b,
        "exr": 2 * r - g - b,
        "srex": r - g - b,
        "trex": 2 * r - g - b,
        "ndi": (g - r) / (g + r + EPS),
    }

    mean_indices = {key: float(np.mean(values)) for key, values in metrics.items()}
    median_indices = {
        key: float(np.median(values)) for key, values in metrics.items()
    }
    return mean_indices, median_indices


if __name__ == "__main__":
    unittest.main()
