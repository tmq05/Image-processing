"""
Web Studio Server (Zero extra dependencies - dùng Python http.server + OpenCV + NumPy)
cho Đồ Án Xử Lý Hình Ảnh: Phát triển vùng từ điểm hạt giống (Seeded Region Growing).

Tự động khởi chạy giao diện hiện đại trong cửa sổ ứng dụng độc lập (Edge/Chrome App Mode)
hoặc trình duyệt mặc định.

Chạy ứng dụng:
    python web_app.py   (hoặc .\run  /  F5)
"""

import base64
import csv
import io
import json
import mimetypes
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

import cv2
import numpy as np

from src.metrics import evaluate_segmentation
from src.region_growing import (
    RegionGrowingConfig,
    _convert_feature_space,
    seeded_region_growing,
    suggest_adaptive_threshold,
)
from src.preprocessing import apply_denoising
from src.edge_detection import detect_edges
from src.synthetic_data import TestScene, get_all_scenes
from src.visualization import make_grid, plot_bar_chart, plot_line_chart, render_overlay

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
RESULTS_DIR = ROOT_DIR / "results"

OVERLAY_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "cyan": (232, 208, 45),
    "coral": (55, 95, 245),
    "gold": (35, 225, 250),
    "violet": (245, 85, 195),
}

GALLERY_TITLES: Dict[str, str] = {
    "dataset_overview.png": "0. Tổng quan 3 bộ ảnh thử nghiệm & Ground Truth",
    "exp1_threshold_iou_color_leakage.png": "Exp 1A. Biểu đồ IoU theo ngưỡng T (Chống tràn màu)",
    "exp1_threshold_leakage_color_leakage.png": "Exp 1B. Biểu đồ Tỷ lệ tràn (%) theo ngưỡng T",
    "exp1_grid_color_leakage.png": "Exp 1C. Lưới ảnh so sánh ngưỡng T (Chống tràn màu)",
    "exp1_threshold_iou_noisy_gray.png": "Exp 1D. Biểu đồ IoU theo ngưỡng T (Ảnh xám nhiễu)",
    "exp1_grid_noisy_gray.png": "Exp 1E. Lưới ảnh so sánh ngưỡng T (Ảnh xám nhiễu)",
    "exp1_threshold_iou_gradient_light.png": "Exp 1F. Biểu đồ IoU theo ngưỡng T (Chiếu sáng lệch)",
    "exp2_seed_iou_gradient_light.png": "Exp 2A. Biểu đồ vị trí hạt giống (Chiếu sáng lệch)",
    "exp2_seed_grid_gradient_light.png": "Exp 2B. Lưới ảnh vị trí hạt giống (Chiếu sáng lệch)",
    "exp2_seed_iou_noisy_gray.png": "Exp 2C. Biểu đồ hạt giống trúng nhiễu (Ảnh xám)",
    "exp2_seed_grid_noisy_gray.png": "Exp 2D. Lưới ảnh hạt giống trúng nhiễu (Ảnh xám)",
    "exp3_denoise_comparison.png": "Exp 3A. So sánh 4 bộ lọc nhiễu trên ảnh xám",
    "exp3_colorspace_edge_comparison.png": "Exp 3B. So sánh Không gian màu & Hàng rào biên",
    "exp4_edge_methods_bar.png": "Exp 4A. Biểu đồ 6 cơ chế biên & Terminal Boundary",
    "exp4_edge_methods_grid.png": "Exp 4B. Lưới ảnh 6 cơ chế biên ở ngưỡng cao (T=52)",
    "exp5_noise_kernel_iou.png": "Exp 5. Ảnh hưởng mức nhiễu Sigma & Kích thước Kernel",
    "exp6_connectivity_bar.png": "Exp 6. So sánh lân cận 4 hướng vs 8 hướng",
}


def _encode_png_b64(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Lỗi mã hóa ảnh PNG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _bgr_to_hex(bgr: Tuple[int, int, int]) -> str:
    b, g, r = max(0, min(255, bgr[0])), max(0, min(255, bgr[1])), max(0, min(255, bgr[2]))
    return f"#{r:02X}{g:02X}{b:02X}"


def _apply_postprocess(mask: np.ndarray, enabled: bool) -> np.ndarray:
    if not enabled or not np.any(mask > 0):
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    h, w = closed.shape
    ff = closed.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    if ff[0, 0] == 0:
        cv2.floodFill(ff, flood_mask, (0, 0), 255)
        holes = cv2.bitwise_not(ff)
        closed = cv2.bitwise_or(closed, holes)
    return closed


def _upscale_mask(mask: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    th, tw = target_hw
    if mask.shape[:2] == (th, tw):
        return mask
    up = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_LINEAR)
    return (up >= 127).astype(np.uint8) * 255


class StudioState:
    """Quản lý trạng thái ảnh đang làm việc (Dual-Resolution) an toàn đa luồng."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.scenes: Dict[str, TestScene] = get_all_scenes(size=320)
        self.current_scene: Optional[TestScene] = None
        self.display_image: Optional[np.ndarray] = None
        self.work_image: Optional[np.ndarray] = None
        self.display_gt: Optional[np.ndarray] = None
        self.work_gt: Optional[np.ndarray] = None
        self.work_scale: float = 1.0
        self.last_survey_rows: List[Dict[str, Any]] = []
        self.last_survey_type: str = "threshold"
        self.set_scene("color_leakage")

    def _set_dual_res(self, full_img: np.ndarray, gt_mask: Optional[np.ndarray]) -> Tuple[int, int]:
        h, w = full_img.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1200:
            s = 1200.0 / float(max_dim)
            disp = cv2.resize(full_img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        else:
            disp = full_img.copy()

        dh, dw = disp.shape[:2]
        self.display_image = disp

        dmax = max(dh, dw)
        if dmax > 460:
            self.work_scale = 460.0 / float(dmax)
            self.work_image = cv2.resize(
                disp,
                (int(round(dw * self.work_scale)), int(round(dh * self.work_scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            self.work_scale = 1.0
            self.work_image = disp.copy()

        if gt_mask is not None:
            self.display_gt = cv2.resize(gt_mask, (dw, dh), interpolation=cv2.INTER_NEAREST)
            wh, ww = self.work_image.shape[:2]
            self.work_gt = cv2.resize(gt_mask, (ww, wh), interpolation=cv2.INTER_NEAREST)
        else:
            self.display_gt = None
            self.work_gt = None

        return dw, dh

    def set_scene(self, scene_key: str) -> Dict[str, Any]:
        scene = self.scenes[scene_key]
        self.current_scene = scene
        dw, dh = self._set_dual_res(scene.image, scene.gt_mask)
        inv = 1.0 / self.work_scale
        sx = int(round(scene.default_seed[0] * inv))
        sy = int(round(scene.default_seed[1] * inv))

        presets: Dict[str, List[List[int]]] = {}
        for k, pts in scene.named_seeds.items():
            presets[k] = [[int(round(px * inv)), int(round(py * inv))] for px, py in pts]

        return {
            "width": dw,
            "height": dh,
            "has_gt": True,
            "default_seed": [sx, sy],
            "seed_presets": presets,
            "histogram": self._compute_histogram(self.work_image),
            "recommended_color_space": scene.color_space,
            "recommended_denoise": "median" if scene_key == "noisy_gray" else "bilateral",
            "recommended_dilate": 1 if scene_key == "color_leakage" else 0,
        }

    def set_uploaded_image(self, img: np.ndarray) -> Dict[str, Any]:
        self.current_scene = None
        dw, dh = self._set_dual_res(img, None)
        cx, cy = dw // 2, dh // 2
        dx, dy = max(16, dw // 7), max(16, dh // 7)
        presets = {
            "Center": [[cx, cy]],
            "Off-Center": [[max(5, cx - dx), max(5, cy - dy)]],
            "Near Boundary": [[min(dw - 6, cx + dx * 2), cy]],
            "Multi-Seed": [
                [max(5, cx - dx), max(5, cy - dy)],
                [cx, cy],
                [min(dw - 6, cx + dx), min(dh - 6, cy + dy)],
            ],
        }
        return {
            "width": dw,
            "height": dh,
            "has_gt": False,
            "default_seed": [cx, cy],
            "seed_presets": presets,
            "histogram": self._compute_histogram(self.work_image),
            "recommended_color_space": "lab",
            "recommended_denoise": "bilateral",
            "recommended_dilate": 0,
        }

    @staticmethod
    def _compute_histogram(img: np.ndarray, bins: int = 48) -> Dict[str, List[float]]:
        """Tính histogram R, G, B, Gray (48 bins chuẩn hóa 0..1) để vẽ trực tiếp trên UI."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img

        def _norm_hist(ch: np.ndarray) -> List[float]:
            h = cv2.calcHist([ch], [0], None, [bins], [0, 256]).flatten()
            mx = float(h.max()) or 1.0
            return [round(float(v) / mx, 3) for v in h]

        return {
            "gray": _norm_hist(gray),
            "r": _norm_hist(bgr[:, :, 2]),
            "g": _norm_hist(bgr[:, :, 1]),
            "b": _norm_hist(bgr[:, :, 0]),
        }

    def get_scene_thumbnails(self) -> Dict[str, str]:
        thumbs: Dict[str, str] = {}
        for k, sc in self.scenes.items():
            small = cv2.resize(sc.image, (88, 88), interpolation=cv2.INTER_AREA)
            if small.ndim == 2:
                small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
            thumbs[k] = _encode_png_b64(small)
        return thumbs

    def run_wavefront_frames(self, payload: Dict[str, Any], num_frames: int = 14) -> List[str]:
        """Sinh chuỗi khung hình mô phỏng từng đợt sóng BFS loang từ hạt giống ra toàn vật thể."""
        from collections import deque

        assert self.work_image is not None
        disp_seeds_raw = payload.get("seeds", [])
        if not disp_seeds_raw:
            return []

        work_seeds = self.display_to_work_seeds(disp_seeds_raw)
        cfg = self.build_config(payload)
        h, w = self.work_image.shape[:2]

        prep = apply_denoising(self.work_image, method=cfg.denoise_method, kernel_size=cfg.denoise_kernel)
        edge_mask, _ = detect_edges(
            prep, method=cfg.edge_method, canny_low=cfg.canny_low,
            canny_high=cfg.canny_high, sobel_threshold=cfg.sobel_threshold, dilate_iter=cfg.edge_dilate_iter,
        )
        feat = _convert_feature_space(prep, cfg.color_space)
        is_gray = feat.ndim == 2

        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)] if cfg.connectivity == 4 else [
            (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]

        visited = np.zeros((h, w), dtype=np.bool_)
        step_order = np.full((h, w), -1, dtype=np.int32)
        edge_bool = edge_mask > 0
        use_edge = cfg.edge_method != "none"
        include_b = bool(cfg.include_boundary_pixel)
        thresh = float(cfg.threshold)
        thresh_sq = thresh * thresh
        dynamic = cfg.reference_mode in ("dynamic_mean", "drift_limited")
        check_drift = cfg.reference_mode == "drift_limited"
        drift_sq = (thresh * float(cfg.drift_factor)) ** 2

        q: deque[Tuple[int, int, int, int]] = deque()  # (x, y, s_idx, wave_depth)
        sums, cnts, inits = [], [], []
        max_wave = 0

        for sx, sy in work_seeds:
            x, y = int(sx), int(sy)
            if 0 <= x < w and 0 <= y < h and not visited[y, x]:
                si = len(sums)
                visited[y, x] = True
                step_order[y, x] = 0
                q.append((x, y, si, 0))
                v0 = float(feat[y, x]) if is_gray else feat[y, x].astype(np.float64)
                sums.append(v0 if is_gray else v0.copy())
                inits.append(v0 if is_gray else v0.copy())
                cnts.append(1)

        while q:
            cx, cy, si, wd = q.popleft()
            if wd > max_wave:
                max_wave = wd
            n_wd = wd + 1
            if is_gray:
                s_ref = float(inits[si])
                ref = (sums[si] / cnts[si]) if dynamic else s_ref
                for dx, dy in neighbors:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and not visited[ny, nx]:
                        is_e = use_edge and edge_bool[ny, nx]
                        if is_e and not include_b:
                            visited[ny, nx] = True
                            continue
                        val = float(feat[ny, nx])
                        if abs(val - ref) <= thresh and (not check_drift or abs(val - s_ref) <= thresh * float(cfg.drift_factor)):
                            visited[ny, nx] = True
                            step_order[ny, nx] = n_wd
                            if not is_e:
                                q.append((nx, ny, si, n_wd))
                                sums[si] += val
                                cnts[si] += 1
                        elif is_e:
                            visited[ny, nx] = True
            else:
                sr = inits[si]
                sr0, sr1, sr2 = float(sr[0]), float(sr[1]), float(sr[2])
                if dynamic:
                    r0, r1, r2 = sums[si][0] / cnts[si], sums[si][1] / cnts[si], sums[si][2] / cnts[si]
                else:
                    r0, r1, r2 = sr0, sr1, sr2
                for dx, dy in neighbors:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and not visited[ny, nx]:
                        is_e = use_edge and edge_bool[ny, nx]
                        if is_e and not include_b:
                            visited[ny, nx] = True
                            continue
                        pix = feat[ny, nx]
                        p0, p1, p2 = float(pix[0]), float(pix[1]), float(pix[2])
                        d0, d1, d2 = p0 - r0, p1 - r1, p2 - r2
                        ok = (d0 * d0 + d1 * d1 + d2 * d2) <= thresh_sq
                        if ok and check_drift:
                            sd0, sd1, sd2 = p0 - sr0, p1 - sr1, p2 - sr2
                            if (sd0 * sd0 + sd1 * sd1 + sd2 * sd2) > drift_sq:
                                ok = False
                        if ok:
                            visited[ny, nx] = True
                            step_order[ny, nx] = n_wd
                            if not is_e:
                                q.append((nx, ny, si, n_wd))
                                sums[si][0] += p0
                                sums[si][1] += p1
                                sums[si][2] += p2
                                cnts[si] += 1
                        elif is_e:
                            visited[ny, nx] = True

        base_bgr = cv2.cvtColor(self.work_image, cv2.COLOR_GRAY2BGR) if self.work_image.ndim == 2 else self.work_image
        ov_color = OVERLAY_COLORS_BGR.get(payload.get("overlay_color", "cyan"), (232, 208, 45))
        ov_alpha = float(payload.get("alpha", 40.0)) / 100.0
        frames: List[str] = []
        max_wave = max(1, max_wave)

        for i in range(0, num_frames + 1):
            cutoff = int(round((i / float(num_frames)) * max_wave))
            prev_cut = -1 if i == 0 else int(round(((i - 1) / float(num_frames)) * max_wave))
            m_cur = ((step_order >= 0) & (step_order <= cutoff)).astype(np.uint8) * 255
            vis = render_overlay(base_bgr, mask=m_cur, seeds=work_seeds, overlay_color=ov_color, alpha=ov_alpha)
            wavefront = (step_order > prev_cut) & (step_order <= cutoff)
            vis[wavefront] = (120, 255, 255)
            frames.append(_encode_png_b64(vis))

        return frames

    def build_report_poster(self, payload: Dict[str, Any]) -> str:
        """Tạo 1 tấm ảnh Poster Báo Cáo tổng hợp 4 bước + dải thông số định lượng để chèn Slide/Word."""
        assert self.display_image is not None and self.work_image is not None
        dh, dw = self.display_image.shape[:2]
        disp_seeds_raw = payload.get("seeds", [])
        disp_seeds = [(int(p[0]), int(p[1])) for p in disp_seeds_raw]
        if not disp_seeds:
            disp_seeds = [(dw // 2, dh // 2)]
        work_seeds = self.display_to_work_seeds([[p[0], p[1]] for p in disp_seeds])

        cfg = self.build_config(payload)
        res = seeded_region_growing(self.work_image, work_seeds, cfg)
        final_mask = _apply_postprocess(res.mask, bool(payload.get("postprocess", False)))
        hi_mask = _upscale_mask(final_mask, (dh, dw))
        hi_edge = _upscale_mask(res.edge_mask, (dh, dw))

        ov_color = OVERLAY_COLORS_BGR.get(payload.get("overlay_color", "cyan"), (232, 208, 45))
        ov_alpha = float(payload.get("alpha", 40.0)) / 100.0

        p1 = render_overlay(self.display_image, seeds=disp_seeds, title="1. Input + Seeds", subtitle=f"{len(disp_seeds)} seed(s)")

        pre_bgr = cv2.cvtColor(res.preprocessed, cv2.COLOR_GRAY2BGR) if res.preprocessed.ndim == 2 else res.preprocessed
        pre_hi = cv2.resize(pre_bgr, (dw, dh), interpolation=cv2.INTER_CUBIC)
        p2 = render_overlay(pre_hi, title=f"2. Denoise ({cfg.denoise_method.upper()})", subtitle=f"Kernel {cfg.denoise_kernel}x{cfg.denoise_kernel}")

        grad_u8 = np.clip(res.grad_map * 1.8, 0, 255).astype(np.uint8)
        grad_heat = cv2.resize(cv2.applyColorMap(grad_u8, cv2.COLORMAP_INFERNO), (dw, dh), interpolation=cv2.INTER_CUBIC)
        grad_heat[hi_edge > 0] = (255, 255, 255)
        p3 = render_overlay(grad_heat, title=f"3. Edge ({cfg.edge_method.upper()})", subtitle=f"Sobel T={cfg.sobel_threshold:.0f}")

        p4 = render_overlay(
            self.display_image, mask=hi_mask, gt_mask=self.display_gt, seeds=disp_seeds,
            edge_mask=hi_edge if bool(payload.get("show_edge", False)) else None,
            overlay_color=ov_color, alpha=ov_alpha,
            title="4. Final Segmentation", subtitle=f"{cfg.color_space.upper()} | T={cfg.threshold:.1f}",
        )

        # Chuẩn hóa chiều cao mỗi ô về 290px để poster gọn đẹp 16:9
        norm_panels = []
        for p in (p1, p2, p3, p4):
            ph, pw = p.shape[:2]
            nw = max(220, int(round(pw * (290.0 / ph))))
            norm_panels.append(cv2.resize(p, (nw, 290), interpolation=cv2.INTER_AREA))

        grid = make_grid(
            norm_panels, cols=4, pad=12,
            banner_title=f"SEEDED REGION GROWING REPORT  |  {cfg.color_space.upper()}  |  T={cfg.threshold:.1f}  |  {cfg.denoise_method.upper()} + {cfg.edge_method.upper()}",
        )

        # Thêm dải chân trang thông số định lượng
        gw = grid.shape[1]
        footer = np.full((46, gw, 3), (36, 24, 16), dtype=np.uint8)
        wh, ww = self.work_image.shape[:2]
        area_px = int((final_mask > 0).sum())
        pct = 100.0 * area_px / float(wh * ww)
        info_txt = f"Area: {area_px:,} px ({pct:.1f}%)   |   Time: {res.elapsed_ms:.1f} ms   |   Conn: {cfg.connectivity}-way   |   Ref: {cfg.reference_mode}"
        if self.work_gt is not None:
            m = evaluate_segmentation(final_mask, self.work_gt)
            info_txt += f"   |   IoU: {m['iou']:.4f}   |   Dice: {m['dice']:.4f}   |   BF1: {m['boundary_f1']:.4f}   |   Leak: {m['leakage_rate']*100:.2f}%"
        cv2.putText(footer, info_txt, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 240, 255), 1, cv2.LINE_AA)
        poster = np.vstack([grid, footer])
        return _encode_png_b64(poster)

    def display_to_work_seeds(self, disp_seeds: List[List[int]]) -> List[Tuple[int, int]]:
        assert self.work_image is not None
        wh, ww = self.work_image.shape[:2]
        out: List[Tuple[int, int]] = []
        for pt in disp_seeds:
            wx = min(ww - 1, max(0, int(round(pt[0] * self.work_scale))))
            wy = min(wh - 1, max(0, int(round(pt[1] * self.work_scale))))
            out.append((wx, wy))
        return out

    @staticmethod
    def build_config(params: Dict[str, Any], edge_override: Optional[str] = None, thresh_override: Optional[float] = None, ref_override: Optional[str] = None) -> RegionGrowingConfig:
        k = int(params.get("denoise_kernel", 5))
        if k % 2 == 0:
            k += 1
        return RegionGrowingConfig(
            threshold=float(thresh_override if thresh_override is not None else params.get("threshold", 26.0)),
            color_space=params.get("color_space", "lab"),
            connectivity=int(params.get("connectivity", 8)),
            reference_mode=ref_override if ref_override is not None else params.get("reference_mode", "dynamic_mean"),
            denoise_method=params.get("denoise_method", "bilateral"),
            denoise_kernel=k,
            edge_method=edge_override if edge_override is not None else params.get("edge_method", "combined"),
            canny_low=35,
            canny_high=110,
            sobel_threshold=float(params.get("sobel_threshold", 24.0)),
            edge_dilate_iter=int(params.get("edge_dilate_iter", 0)),
            include_boundary_pixel=bool(params.get("include_boundary_pixel", True)),
        )

    def run_segment(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.display_image is not None and self.work_image is not None
        dh, dw = self.display_image.shape[:2]
        disp_seeds_raw = payload.get("seeds", [])
        disp_seeds = [(int(p[0]), int(p[1])) for p in disp_seeds_raw]

        left_vis = render_overlay(
            self.display_image, mask=None, gt_mask=self.display_gt, seeds=disp_seeds,
        )

        if not disp_seeds:
            return {
                "left_png": _encode_png_b64(left_vis),
                "right_png": _encode_png_b64(left_vis),
                "raw_png": _encode_png_b64(self.display_image if self.display_image.ndim == 3 else cv2.cvtColor(self.display_image, cv2.COLOR_GRAY2BGR)),
                "area_px": 0,
                "area_pct": 0.0,
                "elapsed_ms": 0.0,
                "seed_hex": "--",
                "mean_hex": "--",
                "metrics": None,
            }

        work_seeds = self.display_to_work_seeds(disp_seeds_raw)
        cfg = self.build_config(payload)
        res = seeded_region_growing(self.work_image, work_seeds, cfg)
        final_work_mask = _apply_postprocess(res.mask, bool(payload.get("postprocess", False)))

        ov_color = OVERLAY_COLORS_BGR.get(payload.get("overlay_color", "cyan"), (232, 208, 45))
        ov_alpha = float(payload.get("alpha", 40.0)) / 100.0
        show_edge = bool(payload.get("show_edge", False)) and cfg.edge_method != "none"
        view_mode = payload.get("view_mode", "overlay")

        hi_mask = _upscale_mask(final_work_mask, (dh, dw))
        hi_edge = _upscale_mask(res.edge_mask, (dh, dw)) if show_edge else None

        if view_mode == "mask":
            right_vis = cv2.cvtColor(hi_mask, cv2.COLOR_GRAY2BGR)
        elif view_mode == "cutout":
            base = cv2.cvtColor(self.display_image, cv2.COLOR_GRAY2BGR) if self.display_image.ndim == 2 else self.display_image.copy()
            right_vis = np.zeros_like(base)
            right_vis[hi_mask > 0] = base[hi_mask > 0]
        elif view_mode == "cutout_white":
            base = cv2.cvtColor(self.display_image, cv2.COLOR_GRAY2BGR) if self.display_image.ndim == 2 else self.display_image.copy()
            right_vis = np.full_like(base, 255)
            right_vis[hi_mask > 0] = base[hi_mask > 0]
        elif view_mode == "cutout_checker":
            # Xuất ảnh PNG RGBA 4 kênh trong suốt thật sự (hiển thị trên nền Caro và tải về trong suốt!)
            base = cv2.cvtColor(self.display_image, cv2.COLOR_GRAY2BGR) if self.display_image.ndim == 2 else self.display_image.copy()
            bgra = cv2.cvtColor(base, cv2.COLOR_BGR2BGRA)
            bgra[:, :, 3] = hi_mask
            right_vis = bgra
        elif view_mode == "quad_pipeline":
            # Bố cục Lưới 4 bước (2x2 Pipeline) trực quan trên cùng 1 khung
            pre_bgr = cv2.cvtColor(res.preprocessed, cv2.COLOR_GRAY2BGR) if res.preprocessed.ndim == 2 else res.preprocessed
            pre_hi = cv2.resize(pre_bgr, (dw, dh), interpolation=cv2.INTER_CUBIC)
            q1 = render_overlay(
                pre_hi, mask=None, seeds=disp_seeds,
                title=f"1. Denoised ({cfg.denoise_method.upper()}) + Seeds",
                subtitle=f"Space: {cfg.color_space.upper()} | {len(disp_seeds)} seed(s)",
            )

            grad_u8 = np.clip(res.grad_map * 1.8, 0, 255).astype(np.uint8)
            grad_heat = cv2.applyColorMap(grad_u8, cv2.COLORMAP_INFERNO)
            grad_hi = cv2.resize(grad_heat, (dw, dh), interpolation=cv2.INTER_CUBIC)
            edge_all_hi = _upscale_mask(res.edge_mask, (dh, dw))
            grad_hi[edge_all_hi > 0] = (255, 255, 255)
            q2 = render_overlay(
                grad_hi, mask=None,
                title=f"2. Edge Control ({cfg.edge_method.upper()})",
                subtitle=f"Sobel T={cfg.sobel_threshold:.0f} | Dilate={cfg.edge_dilate_iter}px",
            )

            mask_bgr = cv2.cvtColor(hi_mask, cv2.COLOR_GRAY2BGR)
            wh_m, ww_m = self.work_image.shape[:2]
            w_area = int((final_work_mask > 0).sum())
            q3 = render_overlay(
                mask_bgr, mask=None,
                title="3. Region Growing Binary Mask",
                subtitle=f"Area: {w_area} px ({100.0 * w_area / (wh_m * ww_m):.1f}%)",
            )

            q4_sub = f"T={cfg.threshold:.1f} | {cfg.reference_mode}"
            if self.work_gt is not None:
                m_q = evaluate_segmentation(final_work_mask, self.work_gt)
                q4_sub = f"IoU={m_q['iou']:.3f} | Dice={m_q['dice']:.3f} | Leak={m_q['leakage_rate']*100:.1f}%"
            q4 = render_overlay(
                self.display_image, mask=hi_mask, gt_mask=self.display_gt,
                seeds=disp_seeds, edge_mask=hi_edge, overlay_color=ov_color, alpha=ov_alpha,
                title="4. Final Segmentation & Boundary",
                subtitle=q4_sub,
            )
            right_vis = make_grid([q1, q2, q3, q4], cols=2, pad=10)
        elif view_mode == "gradient":
            grad_u8 = np.clip(res.grad_map * 1.8, 0, 255).astype(np.uint8)
            grad_heat = cv2.applyColorMap(grad_u8, cv2.COLORMAP_INFERNO)
            right_vis = cv2.resize(grad_heat, (dw, dh), interpolation=cv2.INTER_CUBIC)
            edge_hi = _upscale_mask(res.edge_mask, (dh, dw))
            right_vis[edge_hi > 0] = (255, 255, 255)
        elif view_mode == "denoised":
            pre_bgr = cv2.cvtColor(res.preprocessed, cv2.COLOR_GRAY2BGR) if res.preprocessed.ndim == 2 else res.preprocessed
            right_vis = cv2.resize(pre_bgr, (dw, dh), interpolation=cv2.INTER_CUBIC)
        elif view_mode == "compare_edge":
            cfg_no = self.build_config(payload, edge_override="none")
            r_no = seeded_region_growing(self.work_image, work_seeds, cfg_no)
            m_no = _upscale_mask(_apply_postprocess(r_no.mask, bool(payload.get("postprocess", False))), (dh, dw))

            edge_used = cfg.edge_method if cfg.edge_method != "none" else "combined"
            cfg_yes = self.build_config(payload, edge_override=edge_used)
            r_yes = seeded_region_growing(self.work_image, work_seeds, cfg_yes)
            m_yes = _upscale_mask(_apply_postprocess(r_yes.mask, bool(payload.get("postprocess", False))), (dh, dw))
            e_yes = _upscale_mask(r_yes.edge_mask, (dh, dw)) if bool(payload.get("show_edge", False)) else None

            p1 = render_overlay(
                self.display_image, mask=m_no, gt_mask=self.display_gt, seeds=disp_seeds,
                title="No Edge (Raw)", subtitle=f"Area={100.0 * (m_no > 0).mean():.1f}%",
                overlay_color=ov_color, alpha=ov_alpha,
            )
            p2 = render_overlay(
                self.display_image, mask=m_yes, gt_mask=self.display_gt, seeds=disp_seeds,
                edge_mask=e_yes, title=f"With Edge ({edge_used.upper()})",
                subtitle=f"Area={100.0 * (m_yes > 0).mean():.1f}%",
                overlay_color=ov_color, alpha=ov_alpha,
            )
            right_vis = make_grid([p1, p2], cols=2, pad=8)
        else:
            right_vis = render_overlay(
                self.display_image, mask=hi_mask, gt_mask=self.display_gt,
                seeds=disp_seeds, edge_mask=hi_edge, overlay_color=ov_color, alpha=ov_alpha,
            )

        wh, ww = self.work_image.shape[:2]
        work_area = int((final_work_mask > 0).sum())
        area_pct = round(100.0 * work_area / float(wh * ww), 2)
        metrics = evaluate_segmentation(final_work_mask, self.work_gt) if self.work_gt is not None else None

        raw_bgr = self.display_image if self.display_image.ndim == 3 else cv2.cvtColor(self.display_image, cv2.COLOR_GRAY2BGR)
        return {
            "left_png": _encode_png_b64(left_vis),
            "right_png": _encode_png_b64(right_vis),
            "raw_png": _encode_png_b64(raw_bgr),
            "area_px": work_area,
            "area_pct": area_pct,
            "elapsed_ms": round(res.elapsed_ms, 1),
            "seed_hex": _bgr_to_hex(res.seed_mean_bgr),
            "mean_hex": _bgr_to_hex(res.final_mean_bgr),
            "metrics": metrics,
        }

    def suggest_threshold(self, payload: Dict[str, Any]) -> float:
        assert self.work_image is not None
        disp_seeds = payload.get("seeds", [])
        if not disp_seeds:
            return 26.0
        work_seeds = self.display_to_work_seeds(disp_seeds)
        k = int(payload.get("denoise_kernel", 5))
        if k % 2 == 0:
            k += 1
        return suggest_adaptive_threshold(
            self.work_image,
            work_seeds,
            color_space=payload.get("color_space", "lab"),
            denoise_method=payload.get("denoise_method", "bilateral"),
            denoise_kernel=k,
        )

    def run_sweep_grid(self, payload: Dict[str, Any]) -> str:
        assert self.display_image is not None and self.work_image is not None
        dh, dw = self.display_image.shape[:2]
        disp_seeds_raw = payload.get("seeds", [])
        disp_seeds = [(int(p[0]), int(p[1])) for p in disp_seeds_raw]
        work_seeds = self.display_to_work_seeds(disp_seeds_raw)
        ov_color = OVERLAY_COLORS_BGR.get(payload.get("overlay_color", "cyan"), (232, 208, 45))
        ov_alpha = float(payload.get("alpha", 40.0)) / 100.0

        panels = []
        for th in [12, 24, 38, 55]:
            cfg = self.build_config(payload, thresh_override=float(th))
            res = seeded_region_growing(self.work_image, work_seeds, cfg)
            w_mask = _apply_postprocess(res.mask, bool(payload.get("postprocess", False)))
            h_mask = _upscale_mask(w_mask, (dh, dw))
            sub = f"Area={100.0 * (w_mask > 0).mean():.1f}%"
            if self.work_gt is not None:
                m = evaluate_segmentation(w_mask, self.work_gt)
                sub = f"IoU={m['iou']:.3f} Leak={m['leakage_rate']*100:.0f}%"
            panels.append(
                render_overlay(
                    self.display_image, mask=h_mask, gt_mask=self.display_gt, seeds=disp_seeds,
                    title=f"Threshold T = {th}", subtitle=sub, overlay_color=ov_color, alpha=ov_alpha,
                )
            )
        grid = make_grid(panels, cols=4, pad=10, banner_title="Quick Threshold Sweep (T = 12, 24, 38, 55)")
        return _encode_png_b64(grid)

    def run_survey(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.work_image is not None
        survey_type = payload.get("survey_type", "threshold")
        metric_choice = payload.get("chart_metric", "auto")
        self.last_survey_type = survey_type

        wh, ww = self.work_image.shape[:2]
        total_px = float(wh * ww)
        rows: List[Dict[str, Any]] = []

        if survey_type == "seed":
            if self.current_scene is not None:
                seed_dict = self.current_scene.named_seeds
            else:
                disp_seeds = payload.get("seeds", [])
                work_seeds = self.display_to_work_seeds(disp_seeds) if disp_seeds else [(ww // 2, wh // 2)]
                cx, cy = work_seeds[0]
                dx, dy = max(12, ww // 8), max(12, wh // 8)
                clamp = lambda x, y: (min(ww - 2, max(1, x)), min(wh - 2, max(1, y)))
                seed_dict = {
                    "Center": [clamp(cx, cy)],
                    "Top-Left": [clamp(cx - dx, cy - dy)],
                    "Bot-Right": [clamp(cx + dx, cy + dy)],
                    "Multi-Seed": [clamp(cx - dx, cy - dy), clamp(cx, cy), clamp(cx + dx, cy + dy)],
                }

            for s_label, s_pts in seed_dict.items():
                for mode_vi, ref_code, s_key in [
                    ("Cố định (Fixed)", "fixed_seed", "Fixed Seed"),
                    ("TB động (Dynamic)", "dynamic_mean", "Dynamic Mean"),
                    ("Chống trôi (Drift)", "drift_limited", "Drift-Limited"),
                ]:
                    cfg = self.build_config(payload, ref_override=ref_code)
                    res = seeded_region_growing(self.work_image, s_pts, cfg)
                    mask = _apply_postprocess(res.mask, bool(payload.get("postprocess", False)))
                    area_px = int((mask > 0).sum())
                    area_pct = round(100.0 * area_px / total_px, 2)
                    row: Dict[str, Any] = {
                        "param": s_label, "x_num": 0, "mode": mode_vi, "series_key": s_key,
                        "area_px": area_px, "area_pct": area_pct, "elapsed_ms": round(res.elapsed_ms, 1),
                        "iou": None, "dice": None, "bf1": None, "precision": None, "recall": None, "leak_pct": None,
                    }
                    if self.work_gt is not None:
                        m = evaluate_segmentation(mask, self.work_gt)
                        row.update({
                            "iou": m["iou"], "dice": m["dice"], "bf1": m["boundary_f1"],
                            "precision": m["precision"], "recall": m["recall"],
                            "leak_pct": round(m["leakage_rate"] * 100.0, 2),
                        })
                    rows.append(row)
        else:
            disp_seeds = payload.get("seeds", [])
            work_seeds = self.display_to_work_seeds(disp_seeds) if disp_seeds else [(ww // 2, wh // 2)]
            edge_chosen = payload.get("edge_method", "combined")
            edge_active = edge_chosen if edge_chosen != "none" else "combined"
            thresholds = [8, 12, 16, 20, 26, 32, 40, 50, 65, 80]

            for mode_label, edge_m, s_key in [
                ("Không biên (Raw)", "none", "No Edge (Raw)"),
                (f"Có biên ({edge_active.upper()})", edge_active, f"With Edge ({edge_active.upper()})"),
            ]:
                for th in thresholds:
                    cfg = self.build_config(payload, edge_override=edge_m, thresh_override=float(th))
                    res = seeded_region_growing(self.work_image, work_seeds, cfg)
                    mask = _apply_postprocess(res.mask, bool(payload.get("postprocess", False)))
                    area_px = int((mask > 0).sum())
                    area_pct = round(100.0 * area_px / total_px, 2)
                    row = {
                        "param": f"T = {th}", "x_num": th, "mode": mode_label, "series_key": s_key,
                        "area_px": area_px, "area_pct": area_pct, "elapsed_ms": round(res.elapsed_ms, 1),
                        "iou": None, "dice": None, "bf1": None, "precision": None, "recall": None, "leak_pct": None,
                    }
                    if self.work_gt is not None:
                        m = evaluate_segmentation(mask, self.work_gt)
                        row.update({
                            "iou": m["iou"], "dice": m["dice"], "bf1": m["boundary_f1"],
                            "precision": m["precision"], "recall": m["recall"],
                            "leak_pct": round(m["leakage_rate"] * 100.0, 2),
                        })
                    rows.append(row)

        self.last_survey_rows = rows
        chart_png = self.render_survey_chart(metric_choice)
        return {"rows": rows, "chart_png": chart_png, "has_gt": self.work_gt is not None}

    def render_survey_chart(self, metric_choice: str = "auto") -> str:
        rows = self.last_survey_rows
        if not rows:
            return ""
        has_gt = rows[0]["iou"] is not None

        if metric_choice == "bf1" and has_gt:
            m_key, y_lbl, y_max = "bf1", "Boundary F1", 1.08
        elif metric_choice == "leak_pct" and has_gt:
            m_key, y_lbl, y_max = "leak_pct", "Leakage (%)", 105.0
        elif metric_choice == "area_pct" or not has_gt:
            m_key, y_lbl, y_max = "area_pct", "Area (%)", 105.0
        else:
            m_key, y_lbl, y_max = "iou", "IoU", 1.08

        if self.last_survey_type == "seed":
            cats: List[str] = []
            for r in rows:
                if r["param"] not in cats:
                    cats.append(r["param"])
            series_bar: Dict[str, List[float]] = {}
            for r in rows:
                series_bar.setdefault(r["series_key"], []).append(float(r[m_key]))
            chart_bgr = plot_bar_chart(
                categories=cats, series=series_bar,
                title=f"Seed Position & Reference Strategy ({y_lbl})",
                y_label=y_lbl, y_max=y_max, width=1020, height=440,
            )
        else:
            x_vals = sorted(list({r["x_num"] for r in rows}))
            series_line: Dict[str, List[float]] = {}
            for r in rows:
                series_line.setdefault(r["series_key"], []).append(float(r[m_key]))
            chart_bgr = plot_line_chart(
                x_values=x_vals, series=series_line,
                title=f"Threshold Sensitivity ({y_lbl} vs Threshold T)",
                x_label="Similarity Threshold (T)", y_label=y_lbl,
                y_min=0.0, y_max=y_max, width=1020, height=440,
            )
        return _encode_png_b64(chart_bgr)


STATE = StudioState()


class StudioHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler phục vụ Static Web UI và API xử lý ảnh."""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        path = unquote(self.path.split("?")[0])

        if path == "/api/init":
            gallery = []
            if RESULTS_DIR.exists():
                pngs = sorted(RESULTS_DIR.glob("*.png"), key=lambda p: (0 if p.name in GALLERY_TITLES else 1, p.name))
                for p in pngs:
                    gallery.append({"name": p.name, "title": GALLERY_TITLES.get(p.name, p.name)})
            with STATE.lock:
                thumbs = STATE.get_scene_thumbnails()
            self._send_json({"gallery": gallery, "thumbnails": thumbs})
            return

        if path.startswith("/api/gallery/"):
            fname = Path(path.replace("/api/gallery/", "")).name
            target = (RESULTS_DIR / fname).resolve()
            if not target.exists() or target.parent != RESULTS_DIR.resolve():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/survey_csv":
            with STATE.lock:
                rows = STATE.last_survey_rows
            if not rows:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
            data = ("\ufeff" + buf.getvalue()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="khao_sat_srg.csv"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/shutdown":
            self._send_json({"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        # Phục vụ tệp tĩnh trong web/ (không lưu cache để luôn nhận bản mới nhất)
        rel = "index.html" if path == "/" else path.lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        try:
            payload = self._read_json()
            with STATE.lock:
                if path == "/api/load_scene":
                    info = STATE.set_scene(payload.get("scene", "color_leakage"))
                    self._send_json(info)
                elif path == "/api/upload_image":
                    data_url = payload.get("image_b64", "")
                    b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
                    arr = np.frombuffer(base64.b64decode(b64_part), dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is None:
                        self._send_json({"error": "Không giải mã được ảnh."}, status=400)
                        return
                    info = STATE.set_uploaded_image(img)
                    self._send_json(info)
                elif path == "/api/segment":
                    res = STATE.run_segment(payload)
                    self._send_json(res)
                elif path == "/api/suggest_threshold":
                    t_val = STATE.suggest_threshold(payload)
                    self._send_json({"threshold": t_val})
                elif path == "/api/sweep_grid":
                    grid_png = STATE.run_sweep_grid(payload)
                    self._send_json({"grid_png": grid_png})
                elif path == "/api/animate_wavefront":
                    frames = STATE.run_wavefront_frames(payload)
                    self._send_json({"frames": frames})
                elif path == "/api/export_poster":
                    poster_png = STATE.build_report_poster(payload)
                    self._send_json({"poster_png": poster_png})
                elif path == "/api/survey":
                    res = STATE.run_survey(payload)
                    self._send_json(res)
                elif path == "/api/survey_chart":
                    chart_png = STATE.render_survey_chart(payload.get("chart_metric", "auto"))
                    self._send_json({"chart_png": chart_png})
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def _find_free_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _launch_app_window(url: str) -> None:
    """Ưu tiên mở cửa sổ ứng dụng độc lập (Edge/Chrome App Mode) cho cảm giác như phần mềm Desktop."""
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
            try:
                subprocess.Popen([exe, f"--app={url}", "--window-size=1440,880"])
                return
            except OSError:
                pass
    webbrowser.open(url)


def _stop_previous_instance(port: int = 8765) -> None:
    """Nếu có tiến trình server cũ đang chạy ở cổng mặc định, gửi lệnh tắt gọn để luôn nạp code mới nhất."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/shutdown", timeout=0.6) as _:
            pass
        time.sleep(0.25)
    except Exception:
        pass


def main() -> None:
    _stop_previous_instance(8765)
    port = _find_free_port(8765)
    server = ThreadingHTTPServer(("127.0.0.1", port), StudioHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"=======================================================")
    print(f"  Region Growing Web Studio dang chay tai: {url}")
    print(f"  Nhan Ctrl + C trong cua so nay de tat server.")
    print(f"=======================================================")

    threading.Timer(0.4, lambda: _launch_app_window(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDa tat server.")
        server.server_close()


if __name__ == "__main__":
    main()
