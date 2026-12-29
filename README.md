# cru3d-lab

Mô hình đồ chơi **exact bằng phân số** (`fractions.Fraction`, thư viện
chuẩn thuần) về **chuẩn hoá tư thế (canonicalization) trước khi chấm điểm
bất thường 3D**: mơ hồ khung chuẩn do đối xứng hình, khuyết tật làm lệch
khung, AUROC exact, test-time augmentation tương quan, max-pooling từ
điểm lên vật thể, và gộp nhiều danh mục vào một mô hình thống nhất.

Lấy cảm hứng **chỉ từ abstract** của arXiv:2612.40301 — *Learning
Canonical Representations for Rotation-Invariant and Unified 3D Anomaly
Detection* (Geonu Lee, Kimin Yun, YoungJoon Yoo, nộp 24/12/2026):
CRU3D-AD dùng canonicalizer SO(3)-equivariant huấn luyện bằng pairing
loss + prototype loss, đóng băng rồi huấn luyện bộ chấm điểm từng điểm
trên khuyết tật tổng hợp, không tiền huấn luyện ngoài, không memory
bank; tốt nhất về định vị cấp điểm trong các phương pháp unified trên
Real3D-AD và Anomaly-ShapeNet, phát hiện cấp vật thể cạnh tranh được.
Số liệu qua tìm kiếm toàn văn/tóm tắt phụ: AUROC cấp điểm 85,5%
(Real3D-AD) và 92,1% (Anomaly-ShapeNet), TTA 8 mẫu con nâng lên
87,0%/93,9%, cấp vật thể 78,9%/89,2%, độ lệch chuẩn theo seed xoay
≤0,15 điểm; Real3D-AD 12 danh mục × 4 mẫu train, Anomaly-ShapeNet
1.600 đám mây điểm / 40 danh mục.

> Lab này **không** tái lập dữ liệu hay số đo của bài báo. Nó hình thức
> hoá các cơ chế xung quanh bằng số exact để kiểm chứng.

## Phát hiện chính (benchmark 10 bảng, 26 test)

1. **Đối xứng đặt sàn cứng cho pairing loss:** 24 phép quay bát diện
   sụp thành `24/|G|` khung phân biệt được. Hình đối xứng bậc 2 đã có
   sàn lệch khung `1/2`, bậc 4 là `3/4`, hình lập phương hoàn hảo
   `23/24` — canonicalizer không thể phá mơ hồ do chính hình học, chỉ
   có thể chọn quy ước phá hoà nhất quán. Đây là giới hạn bài báo tự
   thừa nhận với hình có đối xứng không tầm thường.
2. **Lật trục là hàm bậc hai của biên an toàn:** hai trục ứng viên chênh
   điểm margin m, nhiễu đều ±s mỗi trục, thì P(lật) tại m = 0, s/4, s/2,
   s, 3s/2 là `1/2, 49/128, 9/32, 1/8, 1/32` — muốn P(lật) < 3% cần
   margin ≥ 1,5 lần thang nhiễu, và margin ≥ 2s thì không bao giờ lật.
3. **Khuyết tật chỉ lệch khung khi hình gần đối xứng:** độ nghiêng trục
   ~ f·leverage/eigengap. Khuyết tật 5% điểm cho tilt `1/20` khi
   eigengap = 1 nhưng `1` (lật hẳn) khi eigengap = 1/20. Census lưới
   khuyết tật × eigengap: chỉ 14/30 ô giữ tilt < 1/4. Điều kiện "khung
   không đổi khi có khuyết tật" khó nhất đúng ở hình gần đối xứng.
4. **AUROC exact của điểm đếm phiếu:** n=10, p_thường=1/5, p_bất thường
   3/10→4/5 cho AUROC 0,694→0,998; p bằng nhau cho đúng `1/2`. Khoảng
   cách xác suất phiếu, không phải ngưỡng, quyết định AUROC.
5. **TTA 8 mẫu con bị tương quan ăn mòn:** hệ số phương sai
   `(1+7ρ)/8`: ρ=0 cho `1/8` (8 mẫu hiệu dụng), ρ=1/4 còn `11/32`
   (2,91 mẫu), ρ=1/2 còn `9/16` (1,78 mẫu). Mức tăng AUROC TTA báo cáo
   (+1,5/+1,8 điểm) nhất quán với mẫu con tương quan vừa, không phải
   8 lần rút độc lập.
6. **Max-pooling biến FP cấp điểm thành FP cấp vật thể:** p=1/1000 mỗi
   điểm, N=1000 điểm → FP vật thể 63,2%; p·N cố định thì FP ≈ 63%
   bất kể thang. Ngân sách FP vật thể 5% với 10.000 điểm đòi p ≤
   `1/200000` (Bonferroni). Ngược lại khuyết tật 1 điểm TP chỉ `1/2`,
   4 điểm `15/16` — cấp vật thể khó hơn cấp điểm ở cả hai đầu, khớp
   khoảng cách 87,0% (điểm) vs 78,9% (vật thể) của bài báo.
7. **Gộp danh mục chỉ giúp phần tín hiệu dùng chung:** tỉ số phương sai
   `s/C + (1−s)`: C=12, s=1/2 cho `13/24` (giảm ~46%), s=1/4 chỉ
   `37/48`. Tăng C 12→40 ở s=1/2 chỉ cải thiện 0,542→0,512 — nút thắt
   là tỉ lệ dùng chung, không phải số danh mục. Real3D-AD gộp
   12×4=48 mẫu, Anomaly-ShapeNet 1.600 mẫu.
8. **Kích thước khuyết tật tổng hợp lệch thì trả giá theo tỉ số:**
   phát hiện ~ min/max kích thước train/test; census kích thước
   {1,2,4,8,16}² chỉ 13/25 ô đạt ≥1/2, lệch 16 lần còn `1/16`. Huấn
   luyện khuyết tật tổng hợp phải phủ dải kích thước, không chỉ một cỡ.
9. **Ngân sách xoay rất nhỏ:** std 0,15 điểm trên AUROC 85,5 là
   `3/710 ≈ 0,42%` phần dư trên mức ngẫu nhiên; giảm std một nửa bằng
   trung bình seed cần đúng 4 seed. Augmentation brute-force 24 tư thế
   bát diện tốn ×24 suy luận so với một lần canonicalize.

## Chạy

```bash
python3 -m unittest discover -s tests
python3 benchmarks/bench.py
```

## English summary

Exact rational toy models of pose canonicalization for unified 3D
anomaly detection, inspired only by the abstract of arXiv:2612.40301
(CRU3D-AD): symmetry-imposed pairing-loss floors over the 24 octahedral
rotations, quadratic axis-flip probabilities, defect-induced frame tilt
scaling as f/eigengap, exact AUROC of vote-count scores, correlated
test-time augmentation, point-to-object max-pooling false positives,
category pooling variance ratios, and synthetic defect size mismatch.
Standard library only; 26 tests, 10 benchmark tables.
