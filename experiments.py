"""
Script thực nghiệm toàn diện (6 kịch bản khảo sát định lượng) cho thuật toán Phát triển vùng:
- Exp 1: Ảnh hưởng của ngưỡng tương đồng T (IoU & Leakage %) + hiệu quả Terminal Boundary.
- Exp 2: Ảnh hưởng vị trí hạt giống & so sánh Fixed Seed vs Dynamic Mean vs Drift-Limited.
- Exp 3: Đối chiếu bộ lọc nhiễu (None, Gaussian, Median, Bilateral) & không gian màu (Gray, RGB, Lab).
- Exp 4: Đối chiếu phương pháp kiểm soát biên (None, Canny, Sobel, Combined Hard, Terminal, Soft Grad).
- Exp 5: Ảnh hưởng mức nhiễu (sigma = 0..32) và kích thước cửa sổ lọc (Kernel 3x3, 5x5, 7x7).
- Exp 6: So sánh chế độ lân cận 4 hướng (4-connectivity) vs 8 hướng (8-connectivity).
"""

import csv
from pathlib import Path
from typing import Dict, List
import cv2
import numpy as np

from src.region_growing import RegionGrowingConfig, seeded_region_growing
from src.metrics import evaluate_segmentation
from src.synthetic_data import TestScene, get_all_scenes
from src.visualization import make_grid, plot_bar_chart, plot_line_chart, render_overlay

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _save_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Không thể mã hóa PNG cho {path}")
    path.write_bytes(buf.tobytes())


def run_exp1_threshold(scenes: Dict[str, TestScene]) -> List[Dict]:
    """Exp 1: Quét ngưỡng tương đồng T, xuất cả biểu đồ IoU và biểu đồ Tỷ lệ tràn vùng (%)."""
    thresholds = [8, 12, 16, 20, 26, 32, 40, 50, 65, 80]
    all_rows: List[Dict] = []

    for scene_name, scene in scenes.items():
        denoise_best = "median" if scene_name == "noisy_gray" else "bilateral"
        canny_low, canny_high = (45, 130) if scene_name == "noisy_gray" else (30, 95)
        sobel_th = 24.0 if scene_name == "color_leakage" else 30.0
        dil = 1 if scene_name == "color_leakage" else 0

        variants = {
            "Raw SRG": dict(denoise_method="none", edge_method="none", include_boundary_pixel=False),
            f"Denoise ({denoise_best})": dict(denoise_method=denoise_best, edge_method="none", include_boundary_pixel=False),
            "Denoise + Edge (Hard)": dict(denoise_method=denoise_best, edge_method="combined", include_boundary_pixel=False),
            "Denoise + Edge (Terminal)": dict(denoise_method=denoise_best, edge_method="combined", include_boundary_pixel=True),
        }

        iou_curves: Dict[str, List[float]] = {k: [] for k in variants}
        leak_curves: Dict[str, List[float]] = {k: [] for k in variants}

        for v_name, v_kwargs in variants.items():
            for th in thresholds:
                cfg = RegionGrowingConfig(
                    threshold=float(th),
                    color_space=scene.color_space,
                    connectivity=8,
                    reference_mode="dynamic_mean",
                    denoise_kernel=5,
                    canny_low=canny_low,
                    canny_high=canny_high,
                    sobel_threshold=sobel_th,
                    edge_dilate_iter=dil,
                    **v_kwargs,
                )
                res = seeded_region_growing(scene.image, [scene.default_seed], cfg)
                m = evaluate_segmentation(res.mask, scene.gt_mask)

                iou_curves[v_name].append(m["iou"])
                leak_curves[v_name].append(m["leakage_rate"] * 100.0)
                all_rows.append(
                    {
                        "scene": scene_name,
                        "variant": v_name,
                        "threshold": th,
                        "iou": m["iou"],
                        "dice": m["dice"],
                        "boundary_f1": m["boundary_f1"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                        "leakage_rate": m["leakage_rate"],
                        "elapsed_ms": round(res.elapsed_ms, 2),
                    }
                )

        _write_png(
            RESULTS_DIR / f"exp1_threshold_iou_{scene_name}.png",
            plot_line_chart(
                x_values=thresholds,
                series=iou_curves,
                title=f"Threshold Sensitivity (IoU) - {scene.title}",
                x_label="Similarity Threshold (T)",
                y_label="IoU",
                y_min=0.0,
                y_max=1.05,
            ),
        )

        _write_png(
            RESULTS_DIR / f"exp1_threshold_leakage_{scene_name}.png",
            plot_line_chart(
                x_values=thresholds,
                series=leak_curves,
                title=f"Boundary Leakage Rate (%) vs Threshold - {scene.title}",
                x_label="Similarity Threshold (T)",
                y_label="Leakage (%)",
                y_min=0.0,
                y_max=100.0,
            ),
        )

        sample_ts = [12, 26, 40, 65]
        panels = []
        for mode_label, v_key in [("Raw SRG", "Raw SRG"), ("Full+Terminal", "Denoise + Edge (Terminal)")]:
            v_kwargs = variants[v_key]
            for th in sample_ts:
                cfg = RegionGrowingConfig(
                    threshold=float(th),
                    color_space=scene.color_space,
                    connectivity=8,
                    reference_mode="dynamic_mean",
                    denoise_kernel=5,
                    canny_low=canny_low,
                    canny_high=canny_high,
                    sobel_threshold=sobel_th,
                    edge_dilate_iter=dil,
                    **v_kwargs,
                )
                res = seeded_region_growing(scene.image, [scene.default_seed], cfg)
                m = evaluate_segmentation(res.mask, scene.gt_mask)
                panels.append(
                    render_overlay(
                        scene.image,
                        mask=res.mask,
                        gt_mask=scene.gt_mask,
                        seeds=[scene.default_seed],
                        title=f"{mode_label} | T={th}",
                        subtitle=f"IoU={m['iou']:.3f}  Leak={m['leakage_rate']*100:.0f}%",
                    )
                )

        _write_png(
            RESULTS_DIR / f"exp1_grid_{scene_name}.png",
            make_grid(panels, cols=4, banner_title=f"Threshold Comparison (Top: Raw SRG | Bottom: Full+Terminal) - {scene.name}"),
        )

    _save_csv(RESULTS_DIR / "exp1_threshold_results.csv", all_rows)
    return all_rows


def run_exp2_seeds(scenes: Dict[str, TestScene]) -> List[Dict]:
    """Exp 2: Vị trí điểm hạt giống & đối chiếu Fixed Seed vs Dynamic Mean vs Drift-Limited."""
    all_rows: List[Dict] = []

    for scene_name, scene in scenes.items():
        th = 28.0 if scene_name != "color_leakage" else 24.0
        denoise_best = "median" if scene_name == "noisy_gray" else "bilateral"
        canny_low, canny_high = (45, 130) if scene_name == "noisy_gray" else (30, 95)
        sobel_th = 24.0 if scene_name == "color_leakage" else 30.0
        dil = 1 if scene_name == "color_leakage" else 0

        seed_labels = list(scene.named_seeds.keys())
        bar_series: Dict[str, List[float]] = {
            "Raw (Dynamic)": [],
            "Fixed Seed": [],
            "Dynamic Mean": [],
            "Drift-Limited": [],
        }

        panels_visual = []
        for s_label, s_pts in scene.named_seeds.items():
            configs = {
                "Raw (Dynamic)": RegionGrowingConfig(
                    threshold=th, color_space=scene.color_space, reference_mode="dynamic_mean",
                    denoise_method="none", edge_method="none",
                ),
                "Fixed Seed": RegionGrowingConfig(
                    threshold=th, color_space=scene.color_space, reference_mode="fixed_seed",
                    denoise_method=denoise_best, denoise_kernel=5, edge_method="combined",
                    canny_low=canny_low, canny_high=canny_high, sobel_threshold=sobel_th,
                    edge_dilate_iter=dil, include_boundary_pixel=True,
                ),
                "Dynamic Mean": RegionGrowingConfig(
                    threshold=th, color_space=scene.color_space, reference_mode="dynamic_mean",
                    denoise_method=denoise_best, denoise_kernel=5, edge_method="combined",
                    canny_low=canny_low, canny_high=canny_high, sobel_threshold=sobel_th,
                    edge_dilate_iter=dil, include_boundary_pixel=True,
                ),
                "Drift-Limited": RegionGrowingConfig(
                    threshold=th, color_space=scene.color_space, reference_mode="drift_limited",
                    drift_factor=1.75, denoise_method=denoise_best, denoise_kernel=5,
                    edge_method="combined", canny_low=canny_low, canny_high=canny_high,
                    sobel_threshold=sobel_th, edge_dilate_iter=dil, include_boundary_pixel=True,
                ),
            }

            for cfg_name, cfg in configs.items():
                res = seeded_region_growing(scene.image, s_pts, cfg)
                m = evaluate_segmentation(res.mask, scene.gt_mask)
                bar_series[cfg_name].append(m["iou"])

                all_rows.append(
                    {
                        "scene": scene_name,
                        "seed_type": s_label,
                        "method": cfg_name,
                        "threshold": th,
                        "iou": m["iou"],
                        "dice": m["dice"],
                        "boundary_f1": m["boundary_f1"],
                        "leakage_rate": m["leakage_rate"],
                        "elapsed_ms": round(res.elapsed_ms, 2),
                    }
                )

                if cfg_name == "Dynamic Mean":
                    panels_visual.append(
                        render_overlay(
                            scene.image, mask=res.mask, gt_mask=scene.gt_mask, seeds=s_pts,
                            title=f"Seed: {s_label}",
                            subtitle=f"IoU={m['iou']:.3f}  BF1={m['boundary_f1']:.3f}",
                        )
                    )

        _write_png(
            RESULTS_DIR / f"exp2_seed_iou_{scene_name}.png",
            plot_bar_chart(
                categories=seed_labels,
                series=bar_series,
                title=f"Seed Position & Reference Mode (T={int(th)}) - {scene.title}",
                y_label="IoU",
            ),
        )

        _write_png(
            RESULTS_DIR / f"exp2_seed_grid_{scene_name}.png",
            make_grid(
                panels_visual, cols=len(panels_visual),
                banner_title=f"Seed Position Effect (Denoise + Edge + Terminal, T={int(th)}) - {scene.name}",
            ),
        )

    _save_csv(RESULTS_DIR / "exp2_seed_results.csv", all_rows)
    return all_rows


def run_exp3_ablation(scenes: Dict[str, TestScene]) -> List[Dict]:
    """Exp 3: So sánh bộ lọc nhiễu và không gian màu."""
    rows: List[Dict] = []

    ng = scenes["noisy_gray"]
    filter_panels = []
    for f_method in ["none", "gaussian", "median", "bilateral"]:
        cfg = RegionGrowingConfig(
            threshold=28.0, color_space="gray", denoise_method=f_method, denoise_kernel=5,
            edge_method="combined", canny_low=45, canny_high=130, sobel_threshold=30.0,
            include_boundary_pixel=True,
        )
        res = seeded_region_growing(ng.image, [ng.default_seed], cfg)
        m = evaluate_segmentation(res.mask, ng.gt_mask)
        rows.append(
            {
                "experiment": "denoise_filter", "scene": ng.name, "setting": f_method,
                "iou": m["iou"], "dice": m["dice"], "boundary_f1": m["boundary_f1"],
                "leakage_rate": m["leakage_rate"], "elapsed_ms": round(res.elapsed_ms, 2),
            }
        )
        filter_panels.append(
            render_overlay(
                res.preprocessed, mask=res.mask, gt_mask=ng.gt_mask, seeds=[ng.default_seed],
                title=f"Filter: {f_method.upper()}",
                subtitle=f"IoU={m['iou']:.3f}  BF1={m['boundary_f1']:.3f}",
            )
        )

    _write_png(
        RESULTS_DIR / "exp3_denoise_comparison.png",
        make_grid(filter_panels, cols=4, banner_title="Denoising Filter Comparison on Noisy Grayscale (T=28)"),
    )

    cl = scenes["color_leakage"]
    cs_panels = []
    for cs in ["gray", "rgb", "lab"]:
        for edge_m in ["none", "combined"]:
            th = 24.0 if cs != "rgb" else 36.0
            cfg = RegionGrowingConfig(
                threshold=th, color_space=cs, denoise_method="bilateral", denoise_kernel=5,
                edge_method=edge_m, canny_low=30, canny_high=95, sobel_threshold=24.0,
                edge_dilate_iter=1, include_boundary_pixel=True,
            )
            res = seeded_region_growing(cl.image, [cl.default_seed], cfg)
            m = evaluate_segmentation(res.mask, cl.gt_mask)
            rows.append(
                {
                    "experiment": "color_space", "scene": cl.name, "setting": f"{cs}_edge={edge_m}",
                    "iou": m["iou"], "dice": m["dice"], "boundary_f1": m["boundary_f1"],
                    "leakage_rate": m["leakage_rate"], "elapsed_ms": round(res.elapsed_ms, 2),
                }
            )
            cs_panels.append(
                render_overlay(
                    cl.image, mask=res.mask, gt_mask=cl.gt_mask, seeds=[cl.default_seed],
                    edge_mask=res.edge_mask if edge_m != "none" else None,
                    title=f"{cs.upper()} | Edge={edge_m}",
                    subtitle=f"IoU={m['iou']:.3f}  Leak={m['leakage_rate']*100:.0f}%",
                )
            )

    _write_png(
        RESULTS_DIR / "exp3_colorspace_edge_comparison.png",
        make_grid(cs_panels, cols=2, banner_title="Color Space & Edge Barrier Comparison (Color Leakage Scene)"),
    )

    _save_csv(RESULTS_DIR / "exp3_ablation_results.csv", rows)
    return rows


def run_exp4_edge_methods(scenes: Dict[str, TestScene]) -> List[Dict]:
    """
    Exp 4 (Mới): Đối chiếu chi tiết 6 cơ chế kiểm soát biên ở ngưỡng cao dễ tràn (T=52)
    trên kịch bản color_leakage, chứng minh hiệu quả của Terminal Boundary Recovery.
    """
    cl = scenes["color_leakage"]
    th = 52.0
    methods = [
        ("No Edge", dict(edge_method="none", include_boundary_pixel=False, gradient_weight=0.0, edge_dilate_iter=0)),
        ("Soft Grad", dict(edge_method="none", include_boundary_pixel=False, gradient_weight=0.85, edge_dilate_iter=0)),
        ("Canny", dict(edge_method="canny", include_boundary_pixel=True, gradient_weight=0.0, edge_dilate_iter=1)),
        ("Sobel", dict(edge_method="sobel", include_boundary_pixel=True, gradient_weight=0.0, edge_dilate_iter=1)),
        ("Hard Comb.", dict(edge_method="combined", include_boundary_pixel=False, gradient_weight=0.0, edge_dilate_iter=1)),
        ("Term. Comb.", dict(edge_method="combined", include_boundary_pixel=True, gradient_weight=0.0, edge_dilate_iter=1)),
    ]

    rows: List[Dict] = []
    cats: List[str] = []
    iou_vals: List[float] = []
    bf1_vals: List[float] = []
    panels = []

    for label, kw in methods:
        cfg = RegionGrowingConfig(
            threshold=th, color_space="lab", denoise_method="bilateral", denoise_kernel=5,
            canny_low=30, canny_high=95, sobel_threshold=24.0, **kw,
        )
        res = seeded_region_growing(cl.image, [cl.default_seed], cfg)
        m = evaluate_segmentation(res.mask, cl.gt_mask)
        cats.append(label)
        iou_vals.append(m["iou"])
        bf1_vals.append(m["boundary_f1"])

        rows.append(
            {
                "method": label, "threshold": th,
                "iou": m["iou"], "dice": m["dice"], "boundary_f1": m["boundary_f1"],
                "leakage_rate": m["leakage_rate"], "elapsed_ms": round(res.elapsed_ms, 2),
            }
        )
        panels.append(
            render_overlay(
                cl.image, mask=res.mask, gt_mask=cl.gt_mask, seeds=[cl.default_seed],
                title=f"{label} (T={int(th)})",
                subtitle=f"IoU={m['iou']:.3f} BF1={m['boundary_f1']:.3f} Leak={m['leakage_rate']*100:.0f}%",
            )
        )

    _write_png(
        RESULTS_DIR / "exp4_edge_methods_bar.png",
        plot_bar_chart(
            categories=cats,
            series={"IoU": iou_vals, "Boundary F1": bf1_vals},
            title="Edge Control Mechanisms at High Threshold (T=52) - Color Leakage",
            y_label="Score",
        ),
    )
    _write_png(
        RESULTS_DIR / "exp4_edge_methods_grid.png",
        make_grid(panels, cols=3, banner_title="Boundary Control Comparison at High Threshold (T=52)"),
    )
    _save_csv(RESULTS_DIR / "exp4_edge_methods_results.csv", rows)
    return rows


def run_exp5_noise_and_kernel() -> List[Dict]:
    """
    Exp 5 (Mới): Khảo sát ảnh hưởng của cường độ nhiễu Gaussian (sigma = 0..32)
    và kích thước cửa sổ lọc Median/Gaussian (Kernel 3x3, 5x5, 7x7).
    """
    sigmas = [0, 8, 16, 24, 32]
    h = w = 320
    cx, cy, r = 160, 160, 66
    gt = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(gt, (cx, cy), r, 255, -1)

    clean = np.full((h, w), 65.0, dtype=np.float32)
    clean[gt > 0] = 175.0

    configs_k = {
        "No Filter": ("none", 3),
        "Median 3x3": ("median", 3),
        "Median 5x5": ("median", 5),
        "Median 7x7": ("median", 7),
    }
    curves: Dict[str, List[float]] = {k: [] for k in configs_k}
    rows: List[Dict] = []

    for sig in sigmas:
        rng = np.random.default_rng(100 + sig)
        noisy = clean + rng.normal(0.0, float(sig), size=(h, w)).astype(np.float32)
        img_u8 = np.clip(noisy, 0, 255).astype(np.uint8)
        if sig > 0:
            sp = rng.random((h, w))
            p_sp = 0.008 * (sig / 8.0)
            img_u8[sp < p_sp] = 0
            img_u8[sp > (1.0 - p_sp)] = 255

        for name, (d_m, ksize) in configs_k.items():
            cfg = RegionGrowingConfig(
                threshold=26.0, color_space="gray", denoise_method=d_m, denoise_kernel=ksize,
                edge_method="combined", canny_low=45, canny_high=130, sobel_threshold=32.0,
                include_boundary_pixel=True,
            )
            res = seeded_region_growing(img_u8, [(cx, cy)], cfg)
            m = evaluate_segmentation(res.mask, gt)
            curves[name].append(m["iou"])
            rows.append(
                {
                    "noise_sigma": sig, "filter_setting": name,
                    "iou": m["iou"], "dice": m["dice"], "boundary_f1": m["boundary_f1"],
                    "leakage_rate": m["leakage_rate"], "elapsed_ms": round(res.elapsed_ms, 2),
                }
            )

    _write_png(
        RESULTS_DIR / "exp5_noise_kernel_iou.png",
        plot_line_chart(
            x_values=sigmas,
            series=curves,
            title="Noise Level (Sigma) & Filter Kernel Size Sensitivity",
            x_label="Noise Intensity (Gaussian Sigma + Impulse)",
            y_label="IoU",
            y_min=0.0,
            y_max=1.05,
        ),
    )
    _save_csv(RESULTS_DIR / "exp5_noise_kernel_results.csv", rows)
    return rows


def run_exp6_connectivity(scenes: Dict[str, TestScene]) -> List[Dict]:
    """Exp 6 (Mới): So sánh 4-lân cận vs 8-lân cận trên cả 3 kịch bản."""
    rows: List[Dict] = []
    cats: List[str] = []
    iou_4: List[float] = []
    iou_8: List[float] = []

    for scene_name, scene in scenes.items():
        cats.append(scene_name)
        denoise_m = "median" if scene_name == "noisy_gray" else "bilateral"
        for conn in (4, 8):
            cfg = RegionGrowingConfig(
                threshold=18.0,
                color_space=scene.color_space,
                connectivity=conn,
                denoise_method=denoise_m,
                denoise_kernel=5,
                edge_method="combined",
                sobel_threshold=26.0,
                include_boundary_pixel=True,
            )
            res = seeded_region_growing(scene.image, [scene.default_seed], cfg)
            m = evaluate_segmentation(res.mask, scene.gt_mask)
            if conn == 4:
                iou_4.append(m["iou"])
            else:
                iou_8.append(m["iou"])
            rows.append(
                {
                    "scene": scene_name, "connectivity": conn, "threshold": 18.0,
                    "iou": m["iou"], "dice": m["dice"], "boundary_f1": m["boundary_f1"],
                    "area": res.area, "elapsed_ms": round(res.elapsed_ms, 2),
                }
            )

    _write_png(
        RESULTS_DIR / "exp6_connectivity_bar.png",
        plot_bar_chart(
            categories=cats,
            series={"4-Connectivity": iou_4, "8-Connectivity": iou_8},
            title="4-Connectivity vs 8-Connectivity Comparison (T=18)",
            y_label="IoU",
        ),
    )
    _save_csv(RESULTS_DIR / "exp6_connectivity_results.csv", rows)
    return rows


def save_scene_overview(scenes: Dict[str, TestScene]) -> None:
    panels = []
    for scene in scenes.values():
        panels.append(
            render_overlay(
                scene.image, mask=None, gt_mask=scene.gt_mask, seeds=[scene.default_seed],
                title=scene.name, subtitle=f"Space: {scene.color_space.upper()} | Green=GT",
            )
        )
    _write_png(
        RESULTS_DIR / "dataset_overview.png",
        make_grid(panels, cols=3, banner_title="Synthetic Test Dataset with Ground Truth & Default Seed"),
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scenes = get_all_scenes(size=320)

    print("1/7 Lưu tổng quan tập ảnh thử nghiệm...")
    save_scene_overview(scenes)

    print("2/7 Chạy Exp 1: Khảo sát ngưỡng tương đồng (IoU & Leakage)...")
    e1 = run_exp1_threshold(scenes)

    print("3/7 Chạy Exp 2: Khảo sát vị trí hạt giống & chiến lược tham chiếu...")
    e2 = run_exp2_seeds(scenes)

    print("4/7 Chạy Exp 3: Đối chiếu bộ lọc nhiễu & không gian màu...")
    e3 = run_exp3_ablation(scenes)

    print("5/7 Chạy Exp 4: Đối chiếu 6 cơ chế kiểm soát biên & Terminal Boundary...")
    e4 = run_exp4_edge_methods(scenes)

    print("6/7 Chạy Exp 5: Khảo sát cường độ nhiễu & kích thước cửa sổ lọc...")
    e5 = run_exp5_noise_and_kernel()

    print("7/7 Chạy Exp 6: So sánh 4-lân cận vs 8-lân cận...")
    e6 = run_exp6_connectivity(scenes)

    print(f"\nHoàn tất 6 thí nghiệm! Đã lưu toàn bộ kết quả tại: {RESULTS_DIR}")
    print(f"Tổng số cấu hình đã đánh giá: {len(e1) + len(e2) + len(e3) + len(e4) + len(e5) + len(e6)}")


if __name__ == "__main__":
    main()
