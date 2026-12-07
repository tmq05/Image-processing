"""
Module phát hiện biên để kiểm soát ranh giới (Edge Detection for Boundary Control).
Hỗ trợ:
- Canny: tạo mặt nạ biên nhị phân sắc nét.
- Sobel: tính độ lớn gradient và ngưỡng hóa thành ranh giới.
- Combined: kết hợp Canny và Sobel để kiểm soát biên chắc chắn hơn.
"""

from typing import Literal, Tuple
import cv2
import numpy as np

EdgeMethod = Literal["none", "canny", "sobel", "combined"]


def compute_gradient_magnitude(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Tính độ lớn gradient Sobel trên ảnh mức xám hoặc ảnh màu.
    Với ảnh màu, lấy cực đại độ lớn gradient trên 3 kênh để không bỏ sót
    biên khác màu nhưng cùng độ sáng (isoluminant edges).
    """
    if image.ndim == 2:
        gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=ksize)
        gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=ksize)
        mag = cv2.magnitude(gx, gy)
    else:
        mags = []
        for c in range(image.shape[2]):
            ch = image[:, :, c]
            gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=ksize)
            gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=ksize)
            mags.append(cv2.magnitude(gx, gy))
        mag = np.maximum.reduce(mags)

    # Chuẩn hóa nhẹ về thang [0, 255] tương đối (Sobel 3x3 tối đa ~ 1020)
    mag_scaled = np.clip(mag / 4.0, 0.0, 255.0).astype(np.float32)
    return mag_scaled


def detect_edges(
    image: np.ndarray,
    method: EdgeMethod = "canny",
    canny_low: int = 40,
    canny_high: int = 120,
    sobel_threshold: float = 28.0,
    dilate_iter: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phát hiện biên nhằm tạo hàng rào ranh giới cho thuật toán phát triển vùng.

    Parameters
    ----------
    image : np.ndarray
        Ảnh đầu vào (đã hoặc chưa lọc nhiễu), mức xám hoặc BGR.
    method : {"none", "canny", "sobel", "combined"}
        Phương pháp phát hiện biên.
    canny_low, canny_high : int
        Ngưỡng thấp và cao cho bộ phát hiện biên Canny.
    sobel_threshold : float
        Ngưỡng độ lớn gradient (thang 0..255) cho Sobel.
    dilate_iter : int
        Số lần giãn biên (morphological dilation) để bịt các khe hở 1-pixel.

    Returns
    -------
    edge_mask : np.ndarray (uint8, giá trị 0 hoặc 255)
        Mặt nạ ranh giới nhị phân.
    grad_map : np.ndarray (float32, thang 0..255)
        Bản đồ độ lớn gradient Sobel.
    """
    h, w = image.shape[:2]
    grad_map = compute_gradient_magnitude(image, ksize=3)

    if method == "none":
        return np.zeros((h, w), dtype=np.uint8), grad_map

    if image.ndim == 3:
        # Chạy Canny trên từng kênh màu rồi hợp (bitwise OR) để bắt cả biên màu
        canny_channels = [
            cv2.Canny(image[:, :, c], canny_low, canny_high) for c in range(image.shape[2])
        ]
        canny_edges = np.bitwise_or.reduce(canny_channels)
    else:
        canny_edges = cv2.Canny(image, canny_low, canny_high)

    sobel_edges = (grad_map >= sobel_threshold).astype(np.uint8) * 255

    if method == "canny":
        edge_mask = canny_edges
    elif method == "sobel":
        edge_mask = sobel_edges
    elif method == "combined":
        edge_mask = cv2.bitwise_or(canny_edges, sobel_edges)
    else:
        raise ValueError(f"Phương pháp phát hiện biên không hỗ trợ: {method}")

    if dilate_iter > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        edge_mask = cv2.dilate(edge_mask, kernel, iterations=dilate_iter)

    return edge_mask, grad_map
