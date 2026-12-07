# Báo Cáo Thực Nghiệm: Thuật Toán Phát Triển Vùng Từ Điểm Hạt Giống Kết Hợp Lọc Nhiễu Và Phát Hiện Biên

## 1. Giới thiệu & Các cải tiến thuật toán cốt lõi

**Phát triển vùng từ điểm hạt giống (Seeded Region Growing - SRG)** xuất phát từ tập điểm hạt giống $S = \{s_1, \dots, s_k\}$ và mở rộng sang các lân cận (4 hướng hoặc 8 hướng) thỏa điều kiện tương đồng mức xám hoặc màu sắc (RGB / CIE Lab):

$$d\big(f(p),\, \mu_{\text{ref}}\big) + w_g \cdot \|\nabla I(p)\| \le T$$

Bên cạnh pipeline chuẩn **Lọc nhiễu $\to$ Phát hiện biên $\to$ Phát triển vùng**, dự án bổ sung 4 cải tiến quan trọng (`src/region_growing.py`, `src/metrics.py`):

1. **Khôi phục rìa biên kết thúc (*Terminal Boundary Recovery*, `include_boundary_pixel=True`)**:
   - Thay vì loại bỏ hoàn toàn mọi pixel nằm trên mặt nạ biên (khiến vùng bị co hụt 1–2 px ở chu vi), thuật toán cho phép **kết nạp pixel biên làm điểm kết thúc** nếu thỏa độ tương đồng nhưng **không đẩy vào hàng đợi BFS**. Cơ chế này vừa chặn tràn vùng $100\%$, vừa nâng mạnh độ khớp đường biên.
2. **Ba chiến lược tham chiếu**:
   - `fixed_seed`: cố định theo màu trung bình các hạt giống ban đầu.
   - `dynamic_mean`: cập nhật trung bình vùng động $O(1)$ theo tổng tích lũy.
   - `drift_limited`: kết hợp trung bình động ($\le T$) với giới hạn độ trôi màu so với hạt giống gốc ($\le \alpha \cdot T$).
3. **Ước lượng ngưỡng tự động (`suggest_adaptive_threshold`)**: phân tích phân vị và độ lệch chuẩn cục bộ quanh hạt giống để gợi ý ngưỡng $T$ tự động.
4. **Chỉ số đánh giá đường biên (`Boundary F1-Score - BF1`)**: đo độ chính xác khớp đường biên với dung sai $2\text{ px}$ bên cạnh `IoU`, `Dice`, `Precision`, `Recall`, và `Leakage Rate`.

![Tổng quan 3 kịch bản thử nghiệm](results/dataset_overview.png)

---

## 2. Khảo sát 1: Ảnh hưởng của ngưỡng tương đồng ($T$) & Terminal Boundary

Quét ngưỡng $T \in \{8, 12, 16, 20, 26, 32, 40, 50, 65, 80\}$ trên cả 3 kịch bản (`results/exp1_threshold_results.csv`).

### Bảng 1: Đối chiếu trên `color_leakage` (CIE Lab)

| Ngưỡng $T$ | Raw SRG (IoU / Leak) | Denoise Bilateral (IoU / Leak) | Edge Hard (IoU / BF1) | **Edge Terminal (IoU / BF1 / Leak)** |
| :---: | :---: | :---: | :---: | :---: |
| 8 | 0.4636 / 0.00% | 0.8288 / 0.00% | 0.7837 / 0.3847 | **0.9226 / 0.5236 / 0.00%** |
| 16 | 0.9588 / 0.00% | 0.9944 / 0.00% | 0.9216 / 0.7687 | **0.9636 / 0.9387 / 0.00%** |
| 26 | 0.9950 / 0.00% | 0.9950 / 0.00% | 0.9216 / 0.7687 | **0.9636 / 0.9387 / 0.00%** |
| 40 | 0.9954 / 0.01% | 0.9953 / 0.01% | 0.9216 / 0.7687 | **0.9636 / 0.9387 / 0.00%** |
| **50** | **0.3265 / 67.34%** | **0.3262 / 67.38%** | 0.9216 / 0.7687 | **0.9636 / 0.9387 / 0.00%** |
| **80** | **0.1033 / 89.67%** | **0.1031 / 89.69%** | 0.9216 / 0.7687 | **0.9636 / 0.9387 / 0.00%** |

![Biểu đồ IoU theo ngưỡng T](results/exp1_threshold_iou_color_leakage.png)

![Biểu đồ Tỷ lệ tràn vùng theo ngưỡng T](results/exp1_threshold_leakage_color_leakage.png)

![Lưới so sánh trực quan theo ngưỡng T](results/exp1_grid_color_leakage.png)

**Nhận xét**: Khi $T \ge 50$, SRG không biên bị tràn vùng lên tới `89.67%`. Nhờ cơ chế **Terminal Boundary**, cấu hình `Denoise + Edge (Terminal)` nâng `IoU` từ `0.9216` lên **`0.9636`** và tăng `Boundary F1` từ `0.7687` lên **`0.9387`** (+17%) trong khi vẫn duy trì **`Leakage = 0.00%`** xuyên suốt $T = 16 \to 80$.

---

## 3. Khảo sát 2: Ảnh hưởng của điểm hạt giống & Chiến lược tham chiếu

Số liệu từ `results/exp2_seed_results.csv`:
- Trên ảnh nhiễu `noisy_gray`: đặt hạt giống trúng **Noisy Pixel** làm `Raw SRG` dừng ngay ở 1 pixel (`IoU = 0.0001`), còn pipeline có lọc `Median` khôi phục hoàn toàn lên **`IoU = 0.9760`**.
- Trên ảnh chiếu sáng không đều `gradient_light` ($T = 28$): đặt hạt giống ở vùng cực sáng (`Bright Zone`) hoặc cực tối (`Dark Zone`) khiến `Fixed Seed` bị thiếu vùng nặng (`IoU ≈ 0.49–0.52`), trong khi `Dynamic Mean` và `Drift-Limited` đều đạt **`IoU ≈ 0.88–0.90`**, gần tương đương hạt giống tại tâm hoặc **Multi-Seed**.

![Biểu đồ vị trí hạt giống & chiến lược tham chiếu](results/exp2_seed_iou_gradient_light.png)

---

## 4. Khảo sát 3: Đối chiếu Bộ lọc nhiễu & Không gian màu

Số liệu từ `results/exp3_ablation_results.csv`:
- Trên ảnh nhiễu hỗn hợp Gaussian + muối tiêu (`noisy_gray`, $T=28$): `Median` đạt cao nhất (**`IoU = 0.9760`, `BF1 = 0.9963`**), vượt xa `Gaussian` (`0.8647`), `Bilateral` (`0.7995`) và không lọc (`0.5015`).
- Trên `color_leakage`: phân đoạn mức xám (`Gray`) không biên bị tràn nền `86.96%` (`IoU = 0.1303`), trong khi không gian màu `RGB`/`CIE Lab` tách chính xác (`IoU = 0.9950`), và hàng rào biên đa kênh giúp ngay cả `Gray` cũng không bị tràn (`IoU = 0.9636`, `Leakage = 0.00%`).

![So sánh 4 bộ lọc nhiễu](results/exp3_denoise_comparison.png)

---

## 5. Khảo sát 4: So sánh 6 cơ chế Kiểm soát biên ở ngưỡng cao ($T = 52$)

Đánh giá trên `color_leakage` tại ngưỡng dễ tràn $T = 52$ (`results/exp4_edge_methods_results.csv`):

| Cơ chế kiểm soát biên | IoU | Dice | Boundary F1 | Leakage Rate | Thời gian (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| No Edge (Không biên) | 0.3260 | 0.4917 | 0.5002 | 67.40% | 107.04 |
| **Soft Gradient Penalty ($w_g=0.85$)** | **0.9652** | 0.9823 | **0.9755** | **0.00%** | 40.10 |
| **Canny + Terminal** | **0.9839** | **0.9919** | 0.9573 | **0.00%** | 35.60 |
| Sobel + Terminal | 0.9636 | 0.9815 | 0.9387 | 0.00% | 33.77 |
| Combined (Hard Barrier) | 0.9216 | 0.9592 | 0.7687 | 0.00% | 31.77 |
| **Combined + Terminal** | **0.9636** | **0.9815** | **0.9387** | **0.00%** | 33.32 |

![Biểu đồ so sánh 6 cơ chế biên](results/exp4_edge_methods_bar.png)

![Lưới ảnh so sánh 6 cơ chế biên](results/exp4_edge_methods_grid.png)

---

## 6. Khảo sát 5: Cường độ nhiễu ($\sigma$) & Kích thước cửa sổ lọc (`Kernel`)

Quét mức nhiễu $\sigma \in \{0, 8, 16, 24, 32\}$ kết hợp nhiễu xung tăng dần (`results/exp5_noise_kernel_results.csv`):
- $\sigma = 8$: `Median 3×3` đủ đạt `IoU = 0.9989` (không lọc tụt còn `0.0006`).
- $\sigma = 24$: `Median 3×3` thất bại (`IoU = 0.0007`), cần `Median 5×5` (`IoU = 0.9919`).
- $\sigma = 32$ (nhiễu nặng): cả `3×3` và `5×5` đều không khử hết cụm xung dày, chỉ có **`Median 7×7`** giữ vững **`IoU = 0.9756`, `BF1 = 1.0000`**.

![Biểu đồ độ nhạy mức nhiễu và kích thước Kernel](results/exp5_noise_kernel_iou.png)

---

## 7. Khảo sát 6: Lân cận 4 hướng vs Lân cận 8 hướng

Số liệu tại ngưỡng chặt $T = 18$ (`results/exp6_connectivity_results.csv`):
- **8-lân cận** luôn cho độ phủ `IoU` cao hơn **4-lân cận** nhờ lan truyền được qua tiếp xúc chéo (`noisy_gray`: `0.9874` vs `0.9802`; `color_leakage`: `0.9947` vs `0.9826`; `gradient_light`: `0.6430` vs `0.6309`), đổi lại thời gian xử lý tăng nhẹ ~15–25%.

![So sánh lân cận 4 hướng và 8 hướng](results/exp6_connectivity_bar.png)
