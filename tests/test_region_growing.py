"""Unit tests kiểm chứng toàn bộ các thành phần nâng cao của thuật toán Phát triển vùng."""

import unittest
import cv2
import numpy as np

from src.preprocessing import apply_denoising
from src.edge_detection import detect_edges
from src.region_growing import (
    RegionGrowingConfig,
    seeded_region_growing,
    suggest_adaptive_threshold,
)
from src.metrics import compute_boundary_f1, evaluate_segmentation
from src.synthetic_data import get_all_scenes


class TestRegionGrowingPipeline(unittest.TestCase):
    def test_grayscale_uniform_object_and_bf1(self) -> None:
        img = np.full((100, 100), 40, dtype=np.uint8)
        gt = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(img, (50, 50), 22, 190, -1)
        cv2.circle(gt, (50, 50), 22, 255, -1)

        cfg = RegionGrowingConfig(
            threshold=20.0,
            color_space="gray",
            denoise_method="none",
            edge_method="none",
        )
        res = seeded_region_growing(img, [(50, 50)], cfg)
        m = evaluate_segmentation(res.mask, gt)
        self.assertGreaterEqual(m["iou"], 0.99)
        self.assertGreaterEqual(m["boundary_f1"], 0.99)
        self.assertEqual(m["leakage_rate"], 0.0)

    def test_terminal_boundary_improves_iou_without_leakage(self) -> None:
        scenes = get_all_scenes(size=320)
        cl = scenes["color_leakage"]

        cfg_hard = RegionGrowingConfig(
            threshold=52.0,
            color_space="lab",
            denoise_method="bilateral",
            denoise_kernel=5,
            edge_method="combined",
            canny_low=30,
            canny_high=95,
            sobel_threshold=24.0,
            edge_dilate_iter=1,
            include_boundary_pixel=False,
        )
        cfg_term = RegionGrowingConfig(
            threshold=52.0,
            color_space="lab",
            denoise_method="bilateral",
            denoise_kernel=5,
            edge_method="combined",
            canny_low=30,
            canny_high=95,
            sobel_threshold=24.0,
            edge_dilate_iter=1,
            include_boundary_pixel=True,
        )

        res_hard = seeded_region_growing(cl.image, [cl.default_seed], cfg_hard)
        res_term = seeded_region_growing(cl.image, [cl.default_seed], cfg_term)
        m_hard = evaluate_segmentation(res_hard.mask, cl.gt_mask)
        m_term = evaluate_segmentation(res_term.mask, cl.gt_mask)

        # Terminal boundary phải cải thiện rõ IoU so với Hard boundary và không gây tràn vùng lớn
        self.assertGreater(m_term["iou"], m_hard["iou"])
        self.assertLessEqual(m_term["leakage_rate"], 0.02)

    def test_adaptive_threshold_and_drift_limited_mode(self) -> None:
        scenes = get_all_scenes(size=160)
        gl = scenes["gradient_light"]
        t_auto = suggest_adaptive_threshold(gl.image, [gl.default_seed], color_space="lab")
        self.assertGreaterEqual(t_auto, 15.0)
        self.assertLessEqual(t_auto, 60.0)

        cfg_drift = RegionGrowingConfig(
            threshold=30.0,
            color_space="lab",
            reference_mode="drift_limited",
            drift_factor=1.6,
            denoise_method="bilateral",
            edge_method="combined",
        )
        res = seeded_region_growing(gl.image, [gl.default_seed], cfg_drift)
        m = evaluate_segmentation(res.mask, gl.gt_mask)
        self.assertGreater(m["iou"], 0.75)

    def test_denoising_and_connectivity(self) -> None:
        scenes = get_all_scenes(size=160)
        img = scenes["noisy_gray"].image
        for method in ["none", "gaussian", "median", "bilateral"]:
            out = apply_denoising(img, method=method, kernel_size=5)
            self.assertEqual(out.shape, img.shape)

        for em in ["none", "canny", "sobel", "combined"]:
            edge_mask, _ = detect_edges(img, method=em)
            self.assertEqual(edge_mask.shape, img.shape)

        bf1_empty = compute_boundary_f1(np.zeros((20, 20), dtype=bool), np.ones((20, 20), dtype=bool))
        self.assertEqual(bf1_empty, 0.0)

    def test_hsv_cylindrical_color_space(self) -> None:
        # Kiểm chứng không gian màu HSV tọa độ trụ liên tục qua ranh giới đỏ (H=2 vs H=178)
        hsv_img = np.full((80, 80, 3), (100, 180, 120), dtype=np.uint8)
        gt = np.zeros((80, 80), dtype=np.uint8)
        gt[15:65, 15:65] = 255
        hsv_img[15:40, 15:65] = (2, 210, 220)    # Đỏ H=2
        hsv_img[40:65, 15:65] = (178, 210, 220)  # Đỏ H=178 (sát H=2 trên vòng tròn màu!)
        bgr = cv2.cvtColor(hsv_img, cv2.COLOR_HSV2BGR)

        cfg = RegionGrowingConfig(threshold=25.0, color_space="hsv", denoise_method="none", edge_method="none")
        res = seeded_region_growing(bgr, [(40, 28)], cfg)
        m = evaluate_segmentation(res.mask, gt)
        self.assertGreaterEqual(m["iou"], 0.99)


if __name__ == "__main__":
    unittest.main()
