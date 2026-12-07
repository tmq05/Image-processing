"""
Module cài đặt thuật toán Phát triển vùng từ điểm hạt giống (Seeded Region Growing - SRG).
Hỗ trợ:
- Độ tương đồng theo mức xám (Grayscale) hoặc màu (RGB, CIE Lab).
- Lân cận 4 (4-connectivity) và lân cận 8 (8-connectivity).
- 3 Chiến lược tham chiếu:
  + 'dynamic_mean': so sánh với giá trị trung bình vùng cập nhật động O(1).
  + 'fixed_seed': so sánh với giá trị ban đầu tại điểm hạt giống.
  + 'drift_limited': kết hợp trung bình động (<= T) VÀ giới hạn độ lệch so với hạt giống gốc (<= drift_factor * T).
- Kiểm soát ranh giới nâng cao:
  + Hàng rào biên cứng (edge_mask) hoặc phạt gradient mềm (gradient_weight).
  + Terminal Boundary Recovery (`include_boundary_pixel=True`): cho phép gộp pixel biên
    vào vùng nếu thỏa độ tương đồng nhưng KHÔNG đẩy vào hàng đợi BFS -> vừa chặn tràn 100%,
    vừa khôi phục rìa co 1-2px giúp tăng mạnh IoU & Boundary F1.
- Ước lượng ngưỡng tương đồng tự động quanh điểm hạt giống (`suggest_adaptive_threshold`).
"""

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np

from .preprocessing import FilterType, apply_denoising
from .edge_detection import EdgeMethod, detect_edges

ColorSpace = Literal["gray", "rgb", "lab", "hsv"]
ReferenceMode = Literal["dynamic_mean", "fixed_seed", "drift_limited"]
Connectivity = Literal[4, 8]


@dataclass
class RegionGrowingConfig:
    """Cấu hình toàn diện cho pipeline Phát triển vùng."""

    threshold: float = 25.0
    color_space: ColorSpace = "lab"
    connectivity: Connectivity = 8
    reference_mode: ReferenceMode = "dynamic_mean"
    drift_factor: float = 1.65  # Dùng khi reference_mode == 'drift_limited'

    # Tiền xử lý lọc nhiễu
    denoise_method: FilterType = "bilateral"
    denoise_kernel: int = 5
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0

    # Phát hiện biên kiểm soát ranh giới
    edge_method: EdgeMethod = "combined"
    canny_low: int = 40
    canny_high: int = 120
    sobel_threshold: float = 28.0
    edge_dilate_iter: int = 0
    gradient_weight: float = 0.0  # Trọng số phạt gradient (soft edge control)
    include_boundary_pixel: bool = True  # Terminal Boundary Recovery


@dataclass
class RegionGrowingResult:
    """Kết quả trả về của thuật toán Phát triển vùng."""

    mask: np.ndarray  # uint8 (H, W), giá trị 0 hoặc 255
    preprocessed: np.ndarray  # Ảnh sau lọc nhiễu
    edge_mask: np.ndarray  # Bản đồ biên nhị phân (0/255)
    grad_map: np.ndarray  # Bản đồ độ lớn gradient (float32)
    seeds: List[Tuple[int, int]]
    area: int
    elapsed_ms: float
    seed_mean_bgr: Tuple[int, int, int]
    final_mean_bgr: Tuple[int, int, int]
    final_mean: np.ndarray
    config: RegionGrowingConfig = field(default_factory=RegionGrowingConfig)


def _convert_feature_space(image: np.ndarray, color_space: ColorSpace) -> np.ndarray:
    """Chuyển ảnh sang không gian đặc trưng float32 để tính khoảng cách tương đồng."""
    if color_space == "gray":
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        return gray.astype(np.float32)

    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image

    if color_space == "rgb":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    if color_space == "lab":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    if color_space == "hsv":
        # Chuyển HSV sang tọa độ trụ tuần hoàn góc H (0..180 -> 0..2pi)
        # giúp khoảng cách Euclid liên tục qua ranh giới màu đỏ (H=0 <-> H=179)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        ang = hsv[:, :, 0] * (2.0 * np.pi / 180.0)
        sat = hsv[:, :, 1] / 1.4
        val = hsv[:, :, 2] / 1.4
        c1 = sat * np.cos(ang)
        c2 = sat * np.sin(ang)
        return np.stack([c1, c2, val], axis=-1).astype(np.float32)

    raise ValueError(f"Không gian màu không hỗ trợ: {color_space}")


def suggest_adaptive_threshold(
    image: np.ndarray,
    seeds: Sequence[Tuple[int, int]],
    color_space: ColorSpace = "lab",
    denoise_method: FilterType = "bilateral",
    denoise_kernel: int = 5,
    window_radius: int = 14,
) -> float:
    """
    Ước lượng tự động ngưỡng tương đồng T dựa trên độ biến thiên đặc trưng cục bộ
    trong cửa sổ lân cận quanh các điểm hạt giống.
    """
    if not seeds:
        return 25.0

    prep = apply_denoising(image, method=denoise_method, kernel_size=denoise_kernel)
    feat = _convert_feature_space(prep, color_space)
    h, w = feat.shape[:2]

    dists: List[float] = []
    for sx, sy in seeds:
        x, y = int(sx), int(sy)
        if not (0 <= x < w and 0 <= y < h):
            continue
        x0, x1 = max(0, x - window_radius), min(w, x + window_radius + 1)
        y0, y1 = max(0, y - window_radius), min(h, y + window_radius + 1)
        patch = feat[y0:y1, x0:x1]
        center = feat[y, x]
        if feat.ndim == 2:
            d = np.abs(patch - center)
        else:
            d = np.linalg.norm(patch - center, axis=-1)
        # Lấy phân vị 75% trong vùng đồng nhất lân cận để tránh nhiễu biên ngoại lai
        q75 = float(np.percentile(d, 75))
        std_local = float(np.std(d[d <= max(q75, 1.0)]))
        dists.append(q75 + 2.2 * std_local)

    if not dists:
        return 25.0

    base_floor = 16.0 if color_space != "rgb" else 22.0
    est = float(np.mean(dists)) * 1.45 + 8.0
    return round(float(np.clip(est, base_floor, 58.0)), 1)


def _sample_bgr(image: np.ndarray, mask_or_pts) -> Tuple[int, int, int]:
    """Lấy màu BGR trung bình để hiển thị trực quan trên Color Swatch."""
    if image.ndim == 2:
        if isinstance(mask_or_pts, np.ndarray):
            m = mask_or_pts > 0
            v = int(round(float(image[m].mean()))) if np.any(m) else 0
        else:
            vals = [int(image[y, x]) for x, y in mask_or_pts]
            v = int(round(sum(vals) / max(1, len(vals))))
        return (v, v, v)
    else:
        if isinstance(mask_or_pts, np.ndarray):
            m = mask_or_pts > 0
            if not np.any(m):
                return (0, 0, 0)
            mean_px = image[m].mean(axis=0)
        else:
            arr = np.array([image[y, x] for x, y in mask_or_pts], dtype=np.float32)
            mean_px = arr.mean(axis=0)
        return (int(round(mean_px[0])), int(round(mean_px[1])), int(round(mean_px[2])))


def seeded_region_growing(
    image: np.ndarray,
    seeds: List[Tuple[int, int]],
    config: Optional[RegionGrowingConfig] = None,
) -> RegionGrowingResult:
    """Thực hiện phát triển vùng từ tập điểm hạt giống (x, y)."""
    if config is None:
        config = RegionGrowingConfig()

    if not seeds:
        raise ValueError("Cần ít nhất 1 điểm hạt giống (seeds không được rỗng).")

    t0 = time.perf_counter()
    h, w = image.shape[:2]

    # Bước 1: Lọc nhiễu tiền xử lý
    preprocessed = apply_denoising(
        image,
        method=config.denoise_method,
        kernel_size=config.denoise_kernel,
        sigma_color=config.bilateral_sigma_color,
        sigma_space=config.bilateral_sigma_space,
    )

    # Bước 2: Phát hiện biên tạo hàng rào kiểm soát ranh giới
    edge_mask, grad_map = detect_edges(
        preprocessed,
        method=config.edge_method,
        canny_low=config.canny_low,
        canny_high=config.canny_high,
        sobel_threshold=config.sobel_threshold,
        dilate_iter=config.edge_dilate_iter,
    )

    # Bước 3: Chuyển sang không gian đặc trưng
    feat = _convert_feature_space(preprocessed, config.color_space)
    is_gray = feat.ndim == 2

    if config.connectivity == 4:
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    elif config.connectivity == 8:
        neighbors = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
        ]
    else:
        raise ValueError(f"connectivity phải là 4 hoặc 8, nhận được {config.connectivity}")

    visited = np.zeros((h, w), dtype=np.bool_)
    mask = np.zeros((h, w), dtype=np.uint8)
    use_edge_barrier = config.edge_method != "none"
    include_boundary = bool(config.include_boundary_pixel)
    edge_bool = edge_mask > 0
    grad_w = float(config.gradient_weight)
    thresh = float(config.threshold)
    thresh_sq = thresh * thresh

    ref_mode = config.reference_mode
    dynamic = ref_mode in ("dynamic_mean", "drift_limited")
    check_drift = ref_mode == "drift_limited"
    drift_limit = thresh * float(config.drift_factor)
    drift_limit_sq = drift_limit * drift_limit

    queue: deque[Tuple[int, int, int]] = deque()  # (x, y, seed_idx)
    valid_seeds: List[Tuple[int, int]] = []

    # Mỗi hạt giống duy trì trung bình nhánh riêng để khi người dùng click bổ sung
    # vào vùng bóng sáng / vùng tối khác tông (Multi-Seed), nhánh đó vẫn lan phủ kín mượt mà!
    seed_sums: List[Any] = []
    seed_counts: List[int] = []
    seed_init_vals: List[Any] = []

    for sx, sy in seeds:
        x, y = int(sx), int(sy)
        if 0 <= x < w and 0 <= y < h and not visited[y, x]:
            s_idx = len(valid_seeds)
            visited[y, x] = True
            mask[y, x] = 255
            queue.append((x, y, s_idx))
            valid_seeds.append((x, y))
            if is_gray:
                v0 = float(feat[y, x])
                seed_sums.append(v0)
                seed_init_vals.append(v0)
            else:
                v0 = feat[y, x].astype(np.float64)
                seed_sums.append(v0.copy())
                seed_init_vals.append(v0.copy())
            seed_counts.append(1)

    count = len(valid_seeds)
    if count == 0:
        raise ValueError("Không có điểm hạt giống nào nằm trong phạm vi ảnh.")

    # Bước 4: Phát triển vùng theo BFS kết hợp kiểm soát biên & Multi-Seed cục bộ
    if is_gray:
        while queue:
            cx, cy, s_idx = queue.popleft()
            s_ref_f = float(seed_init_vals[s_idx])
            ref_val = (seed_sums[s_idx] / seed_counts[s_idx]) if dynamic else s_ref_f

            for dx, dy in neighbors:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and not visited[ny, nx]:
                    is_edge = use_edge_barrier and edge_bool[ny, nx]
                    if is_edge and not include_boundary:
                        visited[ny, nx] = True
                        continue

                    val = float(feat[ny, nx])
                    dist = abs(val - ref_val)
                    if grad_w > 0.0:
                        dist += grad_w * float(grad_map[ny, nx])

                    if dist <= thresh and (not check_drift or abs(val - s_ref_f) <= drift_limit):
                        visited[ny, nx] = True
                        mask[ny, nx] = 255
                        count += 1
                        if not is_edge:
                            queue.append((nx, ny, s_idx))
                            seed_sums[s_idx] += val
                            seed_counts[s_idx] += 1
                    elif is_edge:
                        visited[ny, nx] = True
    else:
        while queue:
            cx, cy, s_idx = queue.popleft()
            sr = seed_init_vals[s_idx]
            sr0, sr1, sr2 = float(sr[0]), float(sr[1]), float(sr[2])
            if dynamic:
                sc_cnt = seed_counts[s_idx]
                ss = seed_sums[s_idx]
                r0, r1, r2 = ss[0] / sc_cnt, ss[1] / sc_cnt, ss[2] / sc_cnt
            else:
                r0, r1, r2 = sr0, sr1, sr2

            for dx, dy in neighbors:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and not visited[ny, nx]:
                    is_edge = use_edge_barrier and edge_bool[ny, nx]
                    if is_edge and not include_boundary:
                        visited[ny, nx] = True
                        continue

                    pix = feat[ny, nx]
                    p0, p1, p2 = float(pix[0]), float(pix[1]), float(pix[2])
                    d0, d1, d2 = p0 - r0, p1 - r1, p2 - r2
                    dist_sq = d0 * d0 + d1 * d1 + d2 * d2

                    if grad_w > 0.0:
                        accepted = ((dist_sq ** 0.5) + grad_w * float(grad_map[ny, nx])) <= thresh
                    else:
                        accepted = dist_sq <= thresh_sq

                    if accepted and check_drift:
                        sd0, sd1, sd2 = p0 - sr0, p1 - sr1, p2 - sr2
                        if (sd0 * sd0 + sd1 * sd1 + sd2 * sd2) > drift_limit_sq:
                            accepted = False

                    if accepted:
                        visited[ny, nx] = True
                        mask[ny, nx] = 255
                        count += 1
                        if not is_edge:
                            queue.append((nx, ny, s_idx))
                            seed_sums[s_idx][0] += p0
                            seed_sums[s_idx][1] += p1
                            seed_sums[s_idx][2] += p2
                            seed_counts[s_idx] += 1
                    elif is_edge:
                        visited[ny, nx] = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_non_edge = max(1, sum(seed_counts))
    if is_gray:
        final_mean = np.array([sum(seed_sums) / total_non_edge])
    else:
        total_vec = np.sum(seed_sums, axis=0)
        final_mean = total_vec / total_non_edge
    seed_bgr = _sample_bgr(preprocessed, valid_seeds)
    final_bgr = _sample_bgr(preprocessed, mask)

    return RegionGrowingResult(
        mask=mask,
        preprocessed=preprocessed,
        edge_mask=edge_mask,
        grad_map=grad_map,
        seeds=valid_seeds,
        area=count,
        elapsed_ms=elapsed_ms,
        seed_mean_bgr=seed_bgr,
        final_mean_bgr=final_bgr,
        final_mean=final_mean,
        config=config,
    )
