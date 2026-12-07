# Đồ Án Xử Lý Hình Ảnh: Thuật Toán Phát Triển Vùng (Seeded Region Growing) Kết Hợp Lọc Nhiễu & Kiểm Soát Biên

Dự án xây dựng hoàn chỉnh thuật toán **Phát triển vùng từ điểm hạt giống (Seeded Region Growing - SRG)** theo độ tương đồng **mức xám** hoặc **màu sắc (RGB / CIE Lab)**, kết hợp **lọc nhiễu tiền xử lý**, **phát hiện biên kiểm soát ranh giới (kèm khôi phục viền Terminal Boundary)**, bộ **6 kịch bản khảo sát thực nghiệm định lượng** và **ứng dụng GUI 3 Tab chuyên nghiệp**.

## Cấu trúc dự án

```text
F:\Đồ án Xử Lý Hình Ảnh/
├── src/
│   ├── __init__.py
│   ├── preprocessing.py      # Bộ lọc nhiễu: None, Gaussian, Median, Bilateral
│   ├── edge_detection.py     # Phát hiện biên đa kênh: Canny, Sobel, Combined
│   ├── region_growing.py     # SRG nâng cao (Gray/RGB/Lab, 4/8-conn, Fixed/Dynamic/Drift-Limited, Terminal Boundary, Adaptive T)
│   ├── metrics.py            # Chỉ số đánh giá: IoU, Dice, Boundary F1, Precision, Recall, Leakage Rate
│   ├── synthetic_data.py     # Bộ 3 kịch bản ảnh thử nghiệm có Ground Truth
│   └── visualization.py      # Trực quan hóa ảnh & biểu đồ chuẩn chữ không tràn khung
├── tests/
│   └── test_region_growing.py # Bộ kiểm thử tự động (Unit tests)
├── results/                  # Toàn bộ biểu đồ PNG và bảng số liệu CSV của 6 thí nghiệm
├── mãu ảnh/                  # 6 ảnh thử nghiệm thực tế (nhiễu, cùng độ sáng, chói sáng)
├── web/                      # Giao diện Web Vision Studio (HTML/CSS/JS)
├── web_app.py                # Server & cửa sổ ứng dụng Web Vision Studio (chạy mặc định)
├── experiments.py            # Chạy tự động toàn bộ 6 thí nghiệm khảo sát (222 cấu hình)
├── run.bat                   # Chạy nhanh ứng dụng Web Vision Studio
├── requirements.txt          # Thư viện phụ thuộc (numpy, opencv-python)
├── Bao_Cao_Do_An_Xu_Ly_Hinh_Anh.docx  # Báo cáo Word hoàn chỉnh kèm bảng biểu & hình ảnh
├── REPORT.md                 # Báo cáo Markdown tóm tắt 6 thí nghiệm
└── README.md                 # Hướng dẫn cài đặt và sử dụng
```

## Cách chạy nhanh

1. **Mở ứng dụng giao diện (Web Studio)**:
   - Nhấn phím **`F5`** trong IDE, hoặc gõ **`.\run`** trong Terminal, hoặc click đúp [run.bat](run.bat).
2. **Chạy lại toàn bộ 6 thí nghiệm khảo sát**:
   ```powershell
   python experiments.py
   ```
3. **Chạy kiểm thử tự động (Unit tests)**:
   ```powershell
   python -m unittest discover -s tests -v
   ```
