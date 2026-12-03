# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** — `yolo26n.pt`, trọng số YOLO26n huấn luyện trước trên COCO, dùng cho cả ba vòng.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) — 30 ảnh, 100 box gồm 81 `car`, 8 `truck` và 11 `pedestrian`.
- **Cách chọn 20 ảnh vòng 0 và lý do** — Dùng `al.py init --seed 42` để lấy mẫu từ cả 7 đoạn ghi trong pool. Sau khi xem ảnh, thay `d19_047.jpg` bằng `d19_219.jpg` trong cùng đoạn R07 vì `047` và `007` gần như trùng cảnh dừng đèn đỏ. Ảnh `219` bổ sung cảnh xe đi ngược chiều và xe đỗ bên đường. Danh sách cuối có 3 ảnh mỗi đoạn R01, R02, R03, R07, R08, R09 và 2 ảnh R10. Khoảng cách nhỏ nhất giữa hai ảnh cùng đoạn là 4,25 giây.
- **Quy ước tôi tự thêm khi gán nhãn** (bản nháp chờ duyệt) — `d19_272.jpg`: bỏ qua các xe có hình dáng nhà lưu động (RV) khi không đủ dấu hiệu nhận diện là xe con hoặc xe chở hàng theo guideline. Xe chuyên dụng màu trắng có giá thang ở giữa ảnh được gán `truck`.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.699 | 0.827 | 0.810 | 0.818 | 0.895 | 0.407 | 0.794 |
| round0 | 20 | 0.729 | 0.888 | 0.790 | 0.836 | 0.940 | 0.533 | 0.714 |
| round1 | 35 | 0.747 | 0.891 | 0.820 | 0.854 | 0.927 | 0.583 | 0.731 |
| round2 | 50 | 0.779 | 0.904 | 0.850 | 0.876 | 0.942 | 0.700 | 0.697 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 47 / 10 / 0 / 6 / 9 | `d19_085.jpg` (0,9469). Người đi bộ che một phần xe bên phải. Model tách chiếc xe thành hai box. |
| round2 | 15/15 | 34 / 4 / 0 / 7 / 3 | `d19_012.jpg` (0,7863). Dãy xe nhỏ bên trái có vùng chói xen bóng cây. Model bỏ sót một xe và gán nhầm một box ở mép phải. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) — Sau 50 ảnh train, mAP50 tăng từ 0,699 lên 0,779. AP50 của `car` tăng từ 0,895 lên 0,942 và `truck` từ 0,407 lên 0,700, còn `pedestrian` giảm từ 0,794 xuống 0,697.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? — `truck` tăng nhiều nhất. Ở ngưỡng tin cậy 0,25, số nhận nhầm giảm từ 9 xuống 2. `pedestrian` giảm nhiều nhất. Tập train chỉ có 17 box người trên 50 ảnh, có thể chưa đủ ví dụ người nhỏ hoặc bị che.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) — Vòng 2 bỏ sót người ở `d19_084.jpg`. Phần thấy được chỉ rộng 5 px và cao 16 px, giữa các xe. Ở `d19_024.jpg`, model gán `car` (độ tin cậy 0,660) cho chiếc van trắng có nhãn `truck` bên trái. Nhìn từ phía trước, thân chở hàng khó phân biệt.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? — Vòng 0 lấy ảnh từ cả bảy đoạn ghi. Vòng 1 và 2 ưu tiên ảnh có nhiều box với độ tin cậy gần 0,5, như xe bị người che ở `d19_085.jpg` và dãy xe ngược sáng ở `d19_012.jpg`.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? — Mỗi đoạn R04, R05 và R06 chỉ có 10 ảnh. Bộ test có 8 xe tải và 11 người nên vài lần nhận nhầm hoặc bỏ sót đã ảnh hưởng đáng kể đến điểm từng lớp. Khả năng áp dụng sang tuyến đường và điều kiện sáng khác còn chưa rõ.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? — Dừng sau vòng 2 vì đã hoàn thành hai vòng bắt buộc. Nếu có thêm hai giờ, tôi sẽ duyệt ảnh model đã chọn cho vòng 3, rà kỹ người nhỏ và bị che, rồi train và đánh giá trên cùng bộ test.
