"""
Module trực quan hóa kết quả phân đoạn và vẽ biểu đồ chất lượng báo cáo (Publication-Grade)
với cơ chế tự động đo & co giãn cỡ chữ (auto-fit typography), căn phải trục Y, căn giữa trục X,
đảm bảo 100% không tràn khung hay lệch kích thước.
"""

from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np


# Bảng màu BGR hiện đại (Tailwind / Material) độ tương phản cao
PALETTE_BGR: List[Tuple[int, int, int]] = [
    (235, 99, 37),    # Royal Blue (#2563eb)
    (129, 185, 16),   # Emerald (#10b981)
    (68, 68, 239),    # Rose Red (#ef4444)
    (246, 92, 139),   # Violet (#8b5cf6)
    (11, 158, 245),   # Amber (#f59e0b)
    (212, 182, 6),    # Cyan (#06b6d4)
]


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def _put_fitted_text(
    img: np.ndarray,
    text: str,
    x: int,
    y_baseline: int,
    max_width: int,
    base_scale: float = 0.50,
    color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
    align: str = "left",
) -> None:
    """
    Vẽ chữ tự động điều chỉnh fontScale vừa khít max_width và căn lề chính xác
    ('left', 'center', 'right') để không bao giờ bị lệch size hay tràn khung.
    """
    font = cv2.FONT_HERSHEY_DUPLEX if thickness >= 2 else cv2.FONT_HERSHEY_SIMPLEX
    scale = base_scale
    (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
    if max_width > 20 and tw > max_width:
        scale = max(0.30, base_scale * (max_width / float(tw)))
        (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)

    if align == "center":
        draw_x = x - tw // 2
    elif align == "right":
        draw_x = x - tw
    else:
        draw_x = x

    cv2.putText(img, text, (int(draw_x), int(y_baseline)), font, scale, color, thickness, cv2.LINE_AA)


def _draw_rounded_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    radius: int = 8,
    thickness: int = -1,
) -> None:
    """Vẽ hình chữ nhật bo góc sắc nét bằng OpenCV."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def render_overlay(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    gt_mask: Optional[np.ndarray] = None,
    seeds: Optional[Sequence[Tuple[int, int]]] = None,
    edge_mask: Optional[np.ndarray] = None,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    overlay_color: Tuple[int, int, int] = (232, 208, 45),
    alpha: float = 0.40,
) -> np.ndarray:
    """
    Vẽ ảnh kèm lớp phủ vùng phân đoạn, viền Ground Truth (xanh lá),
    viền biên phát hiện (tím hồng), điểm hạt giống (dấu thập đỏ) và thanh tiêu đề chuẩn chữ.
    """
    canvas = _to_bgr(image)
    w_img = canvas.shape[1]

    if mask is not None:
        m = mask > 0
        if np.any(m):
            color_arr = np.array(overlay_color, dtype=np.float32)
            canvas_f = canvas.astype(np.float32)
            canvas_f[m] = (1.0 - alpha) * canvas_f[m] + alpha * color_arr
            canvas = np.clip(canvas_f, 0, 255).astype(np.uint8)

            contours, _ = cv2.findContours(
                (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(canvas, contours, -1, (0, 235, 255), 2, cv2.LINE_AA)

    if edge_mask is not None:
        em = edge_mask > 0
        canvas[em] = (245, 110, 235)

    if gt_mask is not None:
        gt_contours, _ = cv2.findContours(
            (gt_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, gt_contours, -1, (90, 235, 90), 1, cv2.LINE_AA)

    if seeds:
        marker_r = max(5, min(9, w_img // 65))
        for sx, sy in seeds:
            pt = (int(sx), int(sy))
            cv2.circle(canvas, pt, marker_r + 2, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.circle(canvas, pt, marker_r, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, pt, max(2, marker_r - 2), (45, 45, 240), -1, cv2.LINE_AA)
            arm = marker_r + 4
            cv2.line(canvas, (pt[0] - arm, pt[1]), (pt[0] + arm, pt[1]), (45, 45, 240), 1, cv2.LINE_AA)
            cv2.line(canvas, (pt[0], pt[1] - arm), (pt[0], pt[1] + arm), (45, 45, 240), 1, cv2.LINE_AA)

    if title or subtitle:
        header_h = 50 if subtitle else 32
        header = np.full((header_h, w_img, 3), (36, 26, 18), dtype=np.uint8)
        cv2.rectangle(header, (0, 0), (4, header_h), (235, 130, 45), -1)
        cv2.line(header, (0, header_h - 1), (w_img, header_h - 1), (68, 56, 46), 1)
        avail_txt_w = max(40, w_img - 22)

        if title:
            _put_fitted_text(header, title, 12, 21, avail_txt_w, base_scale=0.49, color=(252, 253, 255), thickness=1)
        if subtitle:
            _put_fitted_text(header, subtitle, 12, 41, avail_txt_w, base_scale=0.41, color=(235, 205, 130), thickness=1)
        canvas = np.vstack([header, canvas])

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, canvas.shape[0] - 1), (70, 60, 52), 1)
    return canvas


def make_grid(
    panels: Sequence[np.ndarray],
    cols: int,
    pad: int = 12,
    bg_color: Tuple[int, int, int] = (26, 20, 16),
    banner_title: Optional[str] = None,
) -> np.ndarray:
    """Ghép danh sách ảnh đồng kích thước từng ô thành lưới cols cột thẳng tắp."""
    if not panels:
        raise ValueError("Danh sách panels không được rỗng.")

    # Đồng bộ kích thước mọi panel trước khi ghép để không lệch size
    target_h = max(p.shape[0] for p in panels)
    target_w = max(p.shape[1] for p in panels)
    rows = (len(panels) + cols - 1) // cols

    grid_h = rows * target_h + (rows + 1) * pad
    grid_w = cols * target_w + (cols + 1) * pad
    canvas = np.full((grid_h, grid_w, 3), bg_color, dtype=np.uint8)

    for idx, panel in enumerate(panels):
        p = _to_bgr(panel)
        if (p.shape[0], p.shape[1]) != (target_h, target_w):
            p = cv2.resize(p, (target_w, target_h), interpolation=cv2.INTER_AREA)
        r = idx // cols
        c = idx % cols
        y0 = pad + r * (target_h + pad)
        x0 = pad + c * (target_w + pad)
        canvas[y0 : y0 + target_h, x0 : x0 + target_w] = p

    if banner_title:
        banner_h = 52
        banner = np.full((banner_h, grid_w, 3), (44, 30, 18), dtype=np.uint8)
        cv2.rectangle(banner, (0, banner_h - 3), (grid_w, banner_h), (235, 120, 40), -1)
        _put_fitted_text(
            banner, banner_title, 18, 34, max(80, grid_w - 36),
            base_scale=0.64, color=(255, 255, 255), thickness=2,
        )
        canvas = np.vstack([banner, canvas])

    return canvas


def plot_line_chart(
    x_values: Sequence[float],
    series: Dict[str, Sequence[float]],
    title: str,
    x_label: str,
    y_label: str,
    y_min: float = 0.0,
    y_max: float = 1.05,
    width: int = 1020,
    height: int = 540,
) -> np.ndarray:
    """Vẽ biểu đồ đường chuẩn chữ, căn phải trục Y, căn giữa trục X, Legend vừa khít."""
    img = np.full((height, width, 3), (249, 246, 242), dtype=np.uint8)

    _draw_rounded_rect(img, (14, 14), (width - 14, height - 14), (255, 255, 255), radius=12, thickness=-1)
    _draw_rounded_rect(img, (14, 14), (width - 14, height - 14), (224, 216, 208), radius=12, thickness=1)

    left, right, top, bottom = 92, 265, 82, 78
    plot_w = width - left - right
    plot_h = height - top - bottom

    # Thanh nhấn & tiêu đề tự co giãn không tràn khung
    cv2.rectangle(img, (32, 30), (38, 56), (235, 99, 37), -1)
    _put_fitted_text(img, title, 48, 50, width - 82, base_scale=0.62, color=(45, 32, 20), thickness=2)

    # Khung nền đồ thị
    cv2.rectangle(img, (left, top), (left + plot_w, top + plot_h), (252, 250, 248), -1)
    cv2.rectangle(img, (left, top), (left + plot_w, top + plot_h), (216, 210, 202), 1)

    # Lưới ngang & nhãn trục Y căn phải đều tăm tắp (cách trục đúng 10px)
    num_y_ticks = 5
    for i in range(num_y_ticks + 1):
        val = y_min + (y_max - y_min) * (i / num_y_ticks)
        py = int(top + plot_h - (val - y_min) / (y_max - y_min) * plot_h)
        cv2.line(img, (left, py), (left + plot_w, py), (234, 230, 224), 1)
        tick_str = f"{val:.0f}" if y_max > 5.0 else f"{val:.2f}"
        _put_fitted_text(img, tick_str, left - 10, py + 5, 65, base_scale=0.44, color=(105, 92, 78), align="right")

    # Lưới dọc & nhãn trục X căn giữa chính xác
    x_min, x_max = min(x_values), max(x_values)
    span_x = max(1e-6, x_max - x_min)

    def to_px(xv: float, yv: float) -> Tuple[int, int]:
        px = int(left + (xv - x_min) / span_x * plot_w)
        clamped_y = max(y_min, min(y_max, yv))
        py = int(top + plot_h - (clamped_y - y_min) / (y_max - y_min) * plot_h)
        return px, py

    for xv in x_values:
        px, _ = to_px(xv, y_min)
        cv2.line(img, (px, top), (px, top + plot_h), (240, 237, 233), 1)
        label = f"{int(xv)}" if float(xv).is_integer() else f"{xv:.1f}"
        _put_fitted_text(img, label, px, top + plot_h + 24, 48, base_scale=0.43, color=(105, 92, 78), align="center")

    # Nhãn tên trục X (căn giữa) & trục Y (căn phải trên đỉnh trục)
    _put_fitted_text(img, x_label, left + plot_w // 2, height - 24, plot_w, base_scale=0.49, color=(50, 38, 28), align="center")
    _put_fitted_text(img, y_label, left, top - 12, left + 120, base_scale=0.47, color=(50, 38, 28), align="left")

    # Vùng tô mờ dưới đường
    base_y = top + plot_h
    for idx, (_, y_vals) in enumerate(series.items()):
        color = PALETTE_BGR[idx % len(PALETTE_BGR)]
        pts = [to_px(xv, yv) for xv, yv in zip(x_values, y_vals)]
        if len(pts) >= 2:
            poly = np.array([(pts[0][0], base_y)] + pts + [(pts[-1][0], base_y)], dtype=np.int32)
            overlay = img.copy()
            cv2.fillPoly(overlay, [poly], color)
            cv2.addWeighted(overlay, 0.08, img, 0.92, 0, img)

    # Đường biểu diễn & marker
    for idx, (_, y_vals) in enumerate(series.items()):
        color = PALETTE_BGR[idx % len(PALETTE_BGR)]
        pts = [to_px(xv, yv) for xv, yv in zip(x_values, y_vals)]
        for p1, p2 in zip(pts[:-1], pts[1:]):
            cv2.line(img, p1, p2, color, 3, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(img, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, pt, 4, color, -1, cv2.LINE_AA)

    # Thẻ Legend bo góc bên phải (tự co cỡ chữ cho vừa thẻ)
    legend_x = left + plot_w + 18
    legend_y = top
    legend_w = width - legend_x - 26
    legend_h = max(64, 38 + len(series) * 32)
    _draw_rounded_rect(img, (legend_x, legend_y), (legend_x + legend_w, legend_y + legend_h), (250, 248, 246), radius=8, thickness=-1)
    _draw_rounded_rect(img, (legend_x, legend_y), (legend_x + legend_w, legend_y + legend_h), (220, 214, 206), radius=8, thickness=1)

    _put_fitted_text(img, "LEGEND", legend_x + 12, legend_y + 22, legend_w - 24, base_scale=0.41, color=(125, 112, 98))

    txt_max_w = max(40, legend_w - 50)
    for idx, (name, _) in enumerate(series.items()):
        color = PALETTE_BGR[idx % len(PALETTE_BGR)]
        ly = legend_y + 46 + idx * 30
        cv2.line(img, (legend_x + 12, ly), (legend_x + 34, ly), color, 3, cv2.LINE_AA)
        cv2.circle(img, (legend_x + 23, ly), 4, color, -1, cv2.LINE_AA)
        _put_fitted_text(img, name, legend_x + 42, ly + 5, txt_max_w, base_scale=0.43, color=(45, 35, 25))

    return img


def plot_bar_chart(
    categories: Sequence[str],
    series: Dict[str, Sequence[float]],
    title: str,
    y_label: str = "IoU",
    y_max: float = 1.08,
    width: int = 1020,
    height: int = 520,
) -> np.ndarray:
    """Vẽ biểu đồ cột nhóm hiện đại chuẩn chữ, căn phải trục Y, căn giữa cột và danh mục."""
    img = np.full((height, width, 3), (249, 246, 242), dtype=np.uint8)

    _draw_rounded_rect(img, (14, 14), (width - 14, height - 14), (255, 255, 255), radius=12, thickness=-1)
    _draw_rounded_rect(img, (14, 14), (width - 14, height - 14), (224, 216, 208), radius=12, thickness=1)

    left, right, top, bottom = 88, 255, 82, 78
    plot_w = width - left - right
    plot_h = height - top - bottom

    cv2.rectangle(img, (32, 30), (38, 56), (129, 185, 16), -1)
    _put_fitted_text(img, title, 48, 50, width - 82, base_scale=0.61, color=(45, 32, 20), thickness=2)

    cv2.rectangle(img, (left, top), (left + plot_w, top + plot_h), (252, 250, 248), -1)
    cv2.rectangle(img, (left, top), (left + plot_w, top + plot_h), (216, 210, 202), 1)

    for i in range(6):
        val = (i / 5.0) * (y_max / 1.08 if y_max <= 1.2 else y_max)
        py = int(top + plot_h - (val / y_max) * plot_h)
        cv2.line(img, (left, py), (left + plot_w, py), (234, 230, 224), 1)
        tick_str = f"{val:.0f}" if y_max > 5.0 else f"{val:.2f}"
        _put_fitted_text(img, tick_str, left - 10, py + 5, 62, base_scale=0.44, color=(105, 92, 78), align="right")

    _put_fitted_text(img, y_label, left, top - 12, left + 120, base_scale=0.47, color=(50, 38, 28), align="left")

    n_cats = len(categories)
    n_series = len(series)
    group_w = plot_w / max(1, n_cats)
    bar_w = int(min(38, (group_w * 0.74) / max(1, n_series)))
    total_bars_w = bar_w * n_series
    series_items = list(series.items())

    for ci, cat in enumerate(categories):
        gx_center = int(left + (ci + 0.5) * group_w)
        start_x = gx_center - total_bars_w // 2

        for si, (_, vals) in enumerate(series_items):
            val = float(vals[ci])
            color = PALETTE_BGR[si % len(PALETTE_BGR)]
            bh = int(max(0.0, min(val, y_max)) / y_max * plot_h)
            x1 = start_x + si * bar_w + 3
            x2 = start_x + (si + 1) * bar_w - 3
            y2 = top + plot_h
            y1 = y2 - bh

            if bh > 2:
                _draw_rounded_rect(img, (x1, y1), (x2, y2), color, radius=4, thickness=-1)
                cv2.rectangle(img, (x1, max(y1, y2 - 4)), (x2, y2), color, -1)

            lbl = f"{val:.2f}" if y_max <= 1.5 else f"{val:.1f}"
            _put_fitted_text(img, lbl, (x1 + x2) // 2, max(top + 14, y1 - 6), max(24, bar_w + 6), base_scale=0.35, color=(50, 40, 30), align="center")

        _put_fitted_text(img, cat, gx_center, top + plot_h + 26, int(group_w - 8), base_scale=0.44, color=(50, 40, 30), align="center")

    legend_x = left + plot_w + 18
    legend_y = top
    legend_w = width - legend_x - 26
    legend_h = max(64, 38 + len(series_items) * 32)
    _draw_rounded_rect(img, (legend_x, legend_y), (legend_x + legend_w, legend_y + legend_h), (250, 248, 246), radius=8, thickness=-1)
    _draw_rounded_rect(img, (legend_x, legend_y), (legend_x + legend_w, legend_y + legend_h), (220, 214, 206), radius=8, thickness=1)

    _put_fitted_text(img, "LEGEND", legend_x + 12, legend_y + 22, legend_w - 24, base_scale=0.41, color=(125, 112, 98))

    txt_max_w = max(40, legend_w - 46)
    for si, (name, _) in enumerate(series_items):
        color = PALETTE_BGR[si % len(PALETTE_BGR)]
        ly = legend_y + 46 + si * 30
        _draw_rounded_rect(img, (legend_x + 12, ly - 8), (legend_x + 30, ly + 8), color, radius=3, thickness=-1)
        _put_fitted_text(img, name, legend_x + 38, ly + 5, txt_max_w, base_scale=0.43, color=(45, 35, 25))

    return img
