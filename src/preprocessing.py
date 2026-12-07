"""
Module tiền xử lý và lọc nhiễu ảnh (Denoising / Preprocessing).
Hỗ trợ các bộ lọc phổ biến trong xử lý ảnh:
- Gaussian Filter: làm mịn nhiễu Gaussian.
- Median Filter: khử nhiễu muối tiêu (salt-and-pepper) tốt, bảo toàn biên.
- Bilateral Filter: làm mịn vùng đồng nhất nhưng vẫn giữ sắc nét biên cạnh.
"""

from typing import Literal
import cv2
import numpy as np

FilterType = Literal["none", "gaussian", "median", "bilateral"]


def _ensure_odd_kernel(ksize: int) -> int:
    k = max(1, int(ksize))
    return k if k % 2 == 1 else k + 1


def apply_denoising(
    image: np.ndarray,
    method: FilterType = "bilateral",
    kernel_size: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """
    Áp dụng bộ lọc nhiễu lên ảnh đầu vào (mức xám hoặc BGR).

    Parameters
    ----------
    image : np.ndarray
        Ảnh đầu vào (H, W) hoặc (H, W, 3), dtype uint8.
    method : {"none", "gaussian", "median", "bilateral"}
        Loại bộ lọc nhiễu.
    kernel_size : int
        Kích thước cửa sổ lọc (tự động chuẩn hóa thành số lẻ >= 3 nếu cần).
    sigma_color : float
        Độ lệch chuẩn không gian màu (chỉ dùng cho bilateral).
    sigma_space : float
        Độ lệch chuẩn không gian tọa độ (dùng cho bilateral / gaussian).

    Returns
    -------
    np.ndarray
        Ảnh sau khi lọc nhiễu (cùng kích thước và dtype với ảnh vào).
    """
    if method == "none":
        return image.copy()

    k = _ensure_odd_kernel(max(3, kernel_size))

    if method == "gaussian":
        return cv2.GaussianBlur(image, (k, k), 0)

    if method == "median":
        return cv2.medianBlur(image, k)

    if method == "bilateral":
        # d = kernel_size (đường kính lân cận pixel)
        return cv2.bilateralFilter(image, d=k, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    raise ValueError(f"Phương pháp lọc nhiễu không hỗ trợ: {method}")
