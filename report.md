# Báo cáo Day 17

- **Số ảnh train (`n_train`)**: 55,000 (5,000 ảnh validation, 10,000 ảnh test; mọi lượt phân loại cùng `n_train = 55,000`)
- **Môi trường chạy**: CPU (`device = cpu`, `torch 2.15.0+cpu`, Python 3.11.9 trên Windows)
- **Seed thực nghiệm**: `0, 1, 2`

---

## 1. MLP và CNN

| Model | Config | Tham số | val_acc qua 3 seed (%) | val_shift4 qua 3 seed (%) | test_acc qua 3 seed (%) |
|---|---|---:|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 95.23 ± 0.41 | 27.96 ± 1.01 | 95.83 ± 0.34 |
| `cnn` | `w8-flatten` | 9,098 | 98.09 ± 0.12 | 60.33 ± 1.40 | 98.47 ± 0.11 |

**Vai trò của việc dùng chung kernel (weight sharing):**

- `raw_mlp` duỗi ảnh 28×28 thành vector 784 chiều và gán trọng số riêng cho từng pixel ở lớp ẩn (`784 × 64 + 64 = 50,240` tham số ngay ở tầng đầu). Vì không chia sẻ trọng số giữa các vị trí, một nét chữ dịch nhẹ sang vị trí khác buộc mạng phải học lại từ đầu ở tọa độ mới, dẫn tới nhiều tham số hơn (~5.59×) nhưng `val_acc` thấp hơn (`95.23%`) và sụt mạnh khi dịch ảnh (`val_shift4 = 27.96%`).
- `cnn` dùng cùng một bộ lọc 3×3 trượt qua mọi vùng cục bộ của ảnh (`conv2d` bằng `F.unfold` + nhân ma trận). Nhờ dùng chung kernel, CNN chỉ cần **9,098** tham số (ít hơn 5.59×) mà học được các đặc trưng cục bộ như nét thẳng, cong, góc cạnh tại bất kỳ vị trí nào, giúp `val_acc` đạt **98.09 ± 0.12%** (+2.86 điểm phần trăm) và `val_shift4` tăng hơn gấp đôi lên **60.33 ± 1.40%**.

---

## 2. Xáo pixel ở seed 0

| Model | val_acc ảnh gốc (%) | val_acc ảnh xáo (%) | Chênh lệch (điểm phần trăm) | test_acc gốc → xáo (%) |
|---|---:|---:|---:|---:|
| `raw_mlp` (`default`) | 94.82 | 95.28 | +0.46 | 95.52 → 95.86 |
| `cnn` (`w8-flatten`) | 98.18 | 94.56 | -3.62 | 98.48 → 94.92 |

**Ảnh hưởng của vị trí tương đối giữa các pixel:**

- Với `raw_mlp`, đầu vào bị duỗi phẳng nên thứ tự các chiều pixel là đối xứng hoàn toàn: áp dụng cùng một phép hoán vị cố định lên train/val/test chỉ tương đương đổi thứ tự các hàng của ma trận `W1`. Do đó độ chính xác gần như không đổi (nhiễu ngẫu nhiên +0.46 điểm phần trăm).
- Ngược lại, `cnn` giả định **tính cục bộ không gian 2D** — các pixel cạnh nhau trong khung 3×3 phải nằm kề nhau để tạo thành nét chữ. Khi xáo pixel ngẫu nhiên, các pixel lân cận bị phân tán khắp ảnh, khiến bộ lọc 3×3 và phép gộp vùng `MaxPool2d(2)` không còn bắt được cấu trúc nét chữ; `val_acc` của `cnn` giảm **3.62 điểm phần trăm** xuống **94.56%**, thấp hơn cả `raw_mlp`.

---

## 3. Thử nghiệm ở seed 0

Ngưỡng giữ ở Bước 3 tại seed 0: `val_acc >= 98.18% - 0.50% = 97.68%` (tức `0.9768`).

| Model | Config | Loại thử nghiệm | val_acc (%) | val_shift4 (%) | params | p95_ms | train_s |
|---|---|---|---:|---:|---:|---:|---:|
| `cnn` | `w8-flatten` | Baseline (Bước 2) | 98.18 | 61.40 | 9,098 | 0.970 | 29.7 |
| `cnn` | `w8-flatten-bn` | Đơn lẻ (BatchNorm) | 98.16 | 64.16 | 9,146 | 1.030 | 33.5 |
| `cnn` | `w8-flatten-aug2` | Đơn lẻ (augmentation ±2 px) | 98.02 | 90.94 | 9,098 | 0.825 | 31.4 |
| `cnn_attn` | `default` | Đơn lẻ (kiến trúc CNN+attention) | 97.82 | 86.80 | 15,306 | 5.401 | 46.2 |
| `lstm` | `default` | Đơn lẻ (kiến trúc recurrence) | 96.98 | 49.82 | 24,714 | 0.776 | 16.2 |
| `vit` | `default` | Đơn lẻ (kiến trúc Transformer) | 93.42 | 55.46 | 19,594 | 2.016 | 39.3 |
| `cnn` | `w8-gap` | Đơn lẻ (Global Avg Pooling) | 66.14 | 64.86 | 1,418 | 0.655 | 28.9 |
| `cnn` | `w8-flatten-bn-aug2` | Ghép (BN + aug2) | 97.86 | 89.70 | 9,146 | 0.921 | 33.3 |
| `cnn_attn` | `default-aug2` | Ghép (`cnn_attn` + aug2) | 97.76 | 95.40 | 15,306 | 1.861 | 46.6 |

**So sánh với kiến trúc khác và phân tích đánh đổi:**

- **`lstm` (`24,714` tham số, `recurrence`)**: Đọc ảnh theo từng hàng 28 pixel nên train nhanh nhất (**16.2s**, `p95_ms = 0.776 ms`), nhưng `val_acc = 96.98%` không đạt ngưỡng 97.68% và `val_shift4` tụt còn **49.82%** vì dịch ngang làm toàn bộ vector đầu vào mỗi hàng thay đổi vị trí thành phần.
- **`vit` (`19,594` tham số, `Transformer`)**: Chiếu trực tiếp patch 4×4 thành 49 token mà không có thiên hướng cục bộ của tầng tích chập; trong 2 epoch trên MNIST chưa hội tụ đủ (`val_acc = 93.42%`, `val_shift4 = 55.46%`) dù tốn nhiều thời gian train (**39.3s**) và suy luận (`p95 = 2.016 ms`).
- **`cnn w8-gap` (`1,418` tham số)**: Trung bình toàn ảnh giúp kết quả gần như bất biến theo dịch (`val_acc = 66.14%`, `val_shift4 = 64.86%`), nhưng vứt bỏ hoàn toàn vị trí tương đối giữa các nét (trên/dưới của số 6 và 9, trái/phải của nét ngang) và chỉ còn 16 kênh ở head nên độ chính xác giảm mạnh.
- **`cnn w8-flatten-aug2` (`9,098` tham số)**: Thêm `random_shift` ±2 px giúp `val_shift4` tăng vọt từ `61.40%` lên **90.94%** (+29.54 điểm phần trăm) trong khi giữ `val_acc = 98.02%` và không tăng tham số hay độ trễ (`p95 = 0.825 ms`).
- **`cnn_attn default` (`15,306` tham số, `CNN+attention`)**: Ghép conv stem (bắt nét cục bộ 7×7) với một block self-attention và gộp trung bình trên 49 token. Ngay cả khi chưa augment, `val_shift4` đã đạt **86.80%** (+25.40 điểm phần trăm so với CNN gốc) với `val_acc = 97.82%`, đổi lại tăng ~1.68× tham số, thời gian train (`46.2s` so với `29.7s`) và độ trễ suy luận. Khi ghép với `--augment 2` (`cnn_attn default-aug2`), `val_shift4` đạt **95.40%** mà vẫn giữ `val_acc = 97.76% >= 97.68%`.

---

## 4. Cấu hình đề xuất

- **Model & config chọn**: `cnn_attn` — `default-aug2` (`python train.py --model cnn_attn --augment 2`).
- **Lý do chọn (theo tập validation ở seed 0)**: Trong các cấu hình đạt ngưỡng `val_acc >= 97.68%` tại seed 0 (`cnn w8-flatten-bn` 64.16%, `cnn_attn default` 86.80%, `cnn w8-flatten-bn-aug2` 89.70%, `cnn w8-flatten-aug2` 90.94%, `cnn_attn default-aug2` 95.40%), cấu hình `cnn_attn default-aug2` có `val_shift4` cao nhất (**95.40%**, vượt baseline `61.40%` tới +34.00 điểm phần trăm) trong khi `val_acc = 97.76%` vẫn nằm trong ngưỡng cho phép (-0.42 điểm phần trăm).

**So sánh qua ba seed (`0, 1, 2`):**

| Model & Config | params | val_acc (%) | val_shift4 (%) | test_acc (%) | shift2_acc (%) | shift4_acc (%) | p95_ms (trung vị) | train_s (TB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cnn w8-flatten` (gốc) | 9,098 | 98.09 ± 0.12 | 60.33 ± 1.40 | 98.47 ± 0.11 | 95.29 ± 0.66 | 62.82 ± 1.45 | 0.879 | 29.4 |
| `cnn_attn default-aug2` | 15,306 | 97.57 ± 0.19 | 95.37 ± 0.09 | 98.00 ± 0.15 | 97.64 ± 0.13 | 96.05 ± 0.32 | 1.602 | 40.6 |

Trên tập test qua 3 seed, `cnn_attn default-aug2` chỉ giảm nhẹ độ chính xác ảnh chuẩn (`98.00 ± 0.15%` so với `98.47 ± 0.11%`) nhưng tăng vượt trội khả năng chịu dịch: `shift2_acc` đạt **97.64 ± 0.13%** (+2.35 điểm phần trăm) và `shift4_acc` đạt **96.05 ± 0.32%** (+33.23 điểm phần trăm so với `62.82 ± 1.45%`).

**Rủi ro khi dùng thực tế:**

1. **Ngoài phân phối tăng cường (out-of-distribution):** Mô hình chỉ được train với dịch tịnh tiến ngẫu nhiên tối đa ±2 pixel trên nền đen chuẩn hóa của MNIST; nếu ảnh thực tế bị lệch lớn hơn (>4 pixel làm cắt mất nét chữ), bị xoay, phóng to/thu nhỏ, thay đổi độ dày nét hoặc có nhiễu nền phức tạp thì độ chính xác vẫn có thể giảm mạnh.
2. **Đánh đổi chi phí và độ chính xác ảnh chuẩn:** Qua 3 seed, `val_acc` trung bình của `cnn_attn default-aug2` (`97.57 ± 0.19%`) thấp hơn CNN gốc khoảng `0.52` điểm phần trăm, số tham số gấp ~1.68× (`15,306` vs `9,098`) và độ trễ `p95` trên CPU gấp ~1.8× (`1.602 ms` vs `0.879 ms` trung vị). Nếu hệ thống nhúng đòi hỏi độ trễ dưới 1 ms hoặc tối ưu độ chính xác ảnh căn giữa, `cnn w8-flatten-aug2` là phương án gọn nhẹ thay thế.

---

## 5. Bonus · Diffusion (`diffuse.py`)

Huấn luyện `TinyUNet` (`349,633` tham số, `T = 200`, `epochs = 3`, `n_train = 55,000`) trên CPU mất **872.9s** (loss giảm qua 3 epoch: `0.1323 → 0.0422 → 0.0364`). Kết quả lấy mẫu 64 ảnh bằng `ddim_eta1` (seed 0) ghi trong `diffusion.csv`:

| Số lần gọi mạng (`network_calls`) | Thời gian sinh 64 ảnh (`seconds_for_64`) | ms / lần gọi (`ms_per_call`) | Ảnh mẫu | Nhận xét chất lượng |
|---:|---:|---:|---|---|
| 200 | 12.51 s | 62.5 ms | `samples_200.png` | Nét chữ sắc, nền đen sạch, đa số chữ số nhận diện rõ (`0, 1, 3, 4, 5, 7, 9`). |
| 20 | 1.23 s | 61.3 ms | `samples_20.png` | Nhanh hơn ~10×; chữ số vẫn rõ nét và nền sạch nhưng xuất hiện nhiều nét hơi méo hơn. |
| 5 | 0.48 s | 96.2 ms | `samples_5.png` | Nhanh hơn ~26× nhưng nét bị nhòe, đứt đoạn và còn nhiễu xám mờ trên nền đen. |

**Nhận xét:** Thời gian sinh ảnh tỉ lệ gần như tuyến tính với số lần gọi mạng (`200 → 20` bước giảm số lần gọi 10× thì thời gian giảm từ `12.51s` xuống `1.23s`, ~`61–62 ms` mỗi lượt qua `TinyUNet` cho batch 64; ở 5 bước có phần chi phí khởi tạo cố định nên `ms_per_call` nhỉnh lên `96.2 ms` nhưng tổng thời gian chỉ còn `0.48s`). Giảm số bước lấy mẫu tăng tốc độ sinh ảnh rất mạnh nhưng đánh đổi trực tiếp bằng độ sắc nét và tính liền mạch của chữ số.
