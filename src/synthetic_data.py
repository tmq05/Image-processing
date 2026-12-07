"""
Module sinh bộ ảnh thử nghiệm tổng hợp kèm Ground Truth (GT) và các điểm hạt giống mẫu
để đánh giá định lượng thuật toán Phát triển vùng.

Gồm 3 kịch bản đại diện:
1. noisy_grayscale_scene: Ảnh mức xám có nhiễu Gaussian + muối tiêu (kiểm chứng lọc nhiễu).
2. color_leakage_scene: Ảnh màu có 2 vùng gần màu tiếp giáp nhau (kiểm chứng kiểm soát biên).
3. gradient_lighting_scene: Đối tượng chịu chiếu sáng không đều (kiểm chứng vị trí hạt giống & dynamic mean).
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import cv2
import numpy as np


@dataclass
class TestScene:
    name: str
    title: str
    image: np.ndarray  # uint8 (H, W) hoặc (H, W, 3) BGR
    gt_mask: np.ndarray  # uint8 (H, W), 0 hoặc 255
    default_seed: Tuple[int, int]  # (x, y)
    named_seeds: Dict[str, List[Tuple[int, int]]]
    color_space: str  # "gray" | "lab" | "rgb"


def create_noisy_grayscale_scene(size: int = 320, seed_rng: int = 42) -> TestScene:
    """
    Ảnh mức xám size x size có nền gradient nhẹ + 3 đối tượng + nhiễu Gaussian & Salt-and-Pepper.
    Đối tượng mục tiêu: hình tròn ở trung tâm (mức xám ~172).
    """
    rng = np.random.default_rng(seed_rng)
    h = w = size
    sc = lambda v: int(round(v * size / 320.0))

    # Nền có gradient nhẹ (55 -> 85)
    yy, xx = np.mgrid[0:h, 0:w]
    img = (55.0 + 30.0 * (xx / float(w))).astype(np.float32)

    # Đối tượng phụ 1: hình chữ nhật bên trái (mức xám 122)
    cv2.rectangle(img, (sc(20), sc(40)), (sc(95), sc(270)), 122.0, -1)

    # Đối tượng phụ 2: elip bên phải (mức xám 220)
    cv2.ellipse(img, (sc(265), sc(160)), (sc(35), sc(95)), 0, 0, 360, 220.0, -1)

    # Đối tượng mục tiêu: hình tròn ở trung tâm (mức xám ~170 + biến thiên nhẹ)
    cx, cy, r = sc(155), sc(160), sc(62)
    gt_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(gt_mask, (cx, cy), r, 255, -1)

    dist_center = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    target_intensity = 176.0 - 12.0 * (dist_center / max(1, r))
    img[gt_mask > 0] = target_intensity[gt_mask > 0]

    # Thêm nhiễu Gaussian (sigma = 15)
    img += rng.normal(0.0, 15.0, size=(h, w)).astype(np.float32)
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)

    # Thêm nhiễu muối tiêu (3%)
    sp_rand = rng.random((h, w))
    img_u8[sp_rand < 0.015] = 0
    img_u8[sp_rand > 0.985] = 255

    # Cố định 1 điểm nhiễu muối tại (cx + sc(15), cy - sc(10)) để khảo sát trường hợp hạt giống trúng nhiễu
    noisy_seed = (cx + sc(15), cy - sc(10))
    img_u8[noisy_seed[1], noisy_seed[0]] = 255

    named_seeds = {
        "Center": [(cx, cy)],
        "Off-Center": [(cx - sc(32), cy + sc(25))],
        "Near Edge": [(cx + r - max(2, sc(4)), cy)],
        "Noisy Pixel": [noisy_seed],
        "Multi-Seed": [(cx, cy), (cx - sc(30), cy - sc(20)), (cx + sc(25), cy + sc(25))],
    }

    return TestScene(
        name="noisy_gray",
        title="Noisy Grayscale (Gaussian + Salt&Pepper)",
        image=img_u8,
        gt_mask=gt_mask,
        default_seed=(cx, cy),
        named_seeds=named_seeds,
        color_space="gray",
    )


def create_color_leakage_scene(size: int = 320, seed_rng: int = 7) -> TestScene:
    """
    Ảnh màu size x size với 2 vùng gần màu tiếp giáp nhau (đỏ-cam và cam-vàng)
    ngăn cách bởi biên sắc nét nhưng khoảng cách màu không quá lớn,
    dễ xảy ra tràn vùng (leakage) nếu không có kiểm soát biên.
    """
    rng = np.random.default_rng(seed_rng)
    h = w = size
    sc = lambda v: int(round(v * size / 320.0))
    yy, xx = np.mgrid[0:h, 0:w]

    # Nền xanh dương-xám dịu (BGR)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 155.0 + 15.0 * (yy / h)  # B
    img[:, :, 1] = 135.0 + 10.0 * (xx / w)  # G
    img[:, :, 2] = 110.0  # R

    # Đối tượng liền kề dễ bị tràn sang: khối cam-vàng (BGR: 62, 148, 224)
    neighbor_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(neighbor_mask, (sc(168), sc(70)), (sc(288), sc(250)), 255, -1)
    img[neighbor_mask > 0] = np.array([62.0, 148.0, 224.0], dtype=np.float32)

    # Đối tượng thứ 3 (màu xanh lá) ở góc dưới trái
    green_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(green_mask, (sc(72), sc(260)), sc(36), 255, -1)
    img[green_mask > 0] = np.array([85.0, 185.0, 80.0], dtype=np.float32)

    # Đối tượng mục tiêu: hình tròn màu đỏ-cam (BGR: 68, 118, 226) tiếp giáp trực tiếp khối cam-vàng
    cx, cy, r = sc(112), sc(155), sc(58)
    gt_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(gt_mask, (cx, cy), r, 255, -1)

    # Tạo hiệu ứng đổ bóng nhẹ trên hình tròn mục tiêu
    shade = 1.0 - 0.14 * ((xx - (cx - sc(20))) ** 2 + (yy - (cy - sc(20))) ** 2) / max(1.0, r * r * 2.5)
    shade = np.clip(shade, 0.80, 1.06)
    target_b = 68.0 * shade
    target_g = 116.0 * shade
    target_r = 226.0 * shade

    m = gt_mask > 0
    img[m, 0] = target_b[m]
    img[m, 1] = target_g[m]
    img[m, 2] = target_r[m]

    # Đường viền tối mảnh giữa 2 đối tượng (giống bóng đổ tiếp xúc thực tế)
    cv2.line(img, (sc(169), sc(98)), (sc(169), sc(212)), (42.0, 78.0, 150.0), max(1, sc(2)))

    # Thêm nhiễu màu Gaussian nhẹ (sigma = 7)
    img += rng.normal(0.0, 7.0, size=(h, w, 3)).astype(np.float32)
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)

    named_seeds = {
        "Center": [(cx, cy)],
        "Left Bright": [(cx - sc(28), cy - sc(22))],
        "Right Dark": [(cx + sc(32), cy + sc(18))],
        "Near Boundary": [(cx + r - max(2, sc(5)), cy)],
        "Multi-Seed": [(cx - sc(25), cy - sc(20)), (cx, cy), (cx + sc(28), cy + sc(20))],
    }

    return TestScene(
        name="color_leakage",
        title="Color Adjacent Objects (Boundary Leakage Test)",
        image=img_u8,
        gt_mask=gt_mask,
        default_seed=(cx, cy),
        named_seeds=named_seeds,
        color_space="lab",
    )


def create_gradient_lighting_scene(size: int = 320, seed_rng: int = 123) -> TestScene:
    """
    Ảnh màu size x size có đối tượng elip lớn chịu ánh sáng không đồng đều từ trên-trái xuống dưới-phải.
    Dùng để khảo sát ảnh hưởng rõ rệt của vị trí điểm hạt giống và chế độ fixed_seed vs dynamic_mean.
    """
    rng = np.random.default_rng(seed_rng)
    h = w = size
    sc = lambda v: int(round(v * size / 320.0))
    yy, xx = np.mgrid[0:h, 0:w]

    # Nền tối có vân nhẹ (BGR)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 58.0 + 14.0 * np.sin(xx / max(1.0, 28.0 * size / 320.0))
    img[:, :, 1] = 52.0 + 10.0 * np.cos(yy / max(1.0, 28.0 * size / 320.0))
    img[:, :, 2] = 48.0

    # Đối tượng mục tiêu: hình elip lớn màu xanh ngọc có gradient ánh sáng mạnh từ trên-trái sang dưới-phải
    cx, cy = sc(160), sc(160)
    ax, ay = sc(92), sc(68)
    gt_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(gt_mask, (cx, cy), (ax, ay), -15, 0, 360, 255, -1)

    # Hệ số chiếu sáng biến thiên từ ~1.25 (trên-trái) đến ~0.65 (dưới-phải)
    light = 1.25 - 0.60 * (((xx - (cx - ax)) / max(1.0, 2.0 * ax)) * 0.65 + ((yy - (cy - ay)) / max(1.0, 2.0 * ay)) * 0.35)
    light = np.clip(light, 0.58, 1.32)

    m = gt_mask > 0
    img[m, 0] = 175.0 * light[m]  # B
    img[m, 1] = 185.0 * light[m]  # G
    img[m, 2] = 65.0 * light[m]   # R

    # Thêm nhiễu Gaussian nhẹ (sigma = 6)
    img += rng.normal(0.0, 6.0, size=(h, w, 3)).astype(np.float32)
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)

    named_seeds = {
        "Center": [(cx, cy)],
        "Bright Zone": [(cx - sc(58), cy - sc(28))],
        "Dark Zone": [(cx + sc(58), cy + sc(26))],
        "Near Edge": [(cx, cy - ay + max(3, sc(8)))],
        "Multi-Seed": [(cx - sc(55), cy - sc(25)), (cx, cy), (cx + sc(55), cy + sc(25))],
    }

    return TestScene(
        name="gradient_light",
        title="Uneven Lighting Object (Seed Position Test)",
        image=img_u8,
        gt_mask=gt_mask,
        default_seed=(cx, cy),
        named_seeds=named_seeds,
        color_space="lab",
    )


def get_all_scenes(size: int = 320) -> Dict[str, TestScene]:
    """Trả về từ điển đầy đủ 3 bộ ảnh thử nghiệm."""
    scenes = [
        create_noisy_grayscale_scene(size=size),
        create_color_leakage_scene(size=size),
        create_gradient_lighting_scene(size=size),
    ]
    return {s.name: s for s in scenes}
