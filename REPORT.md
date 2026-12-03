# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** yolo26n.pt
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, car 84, truck 9, pedestrian 11
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** : Lấy 20 ảnh mặc định theo seed --42
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Không có quy ước mới, theo guideline đã cho

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model    | Ảnh train | mAP50 | Precision | Recall |    F1 | AP50 car | AP50 truck | AP50 pedestrian |
| -------- | --------: | ----: | --------: | -----: | ----: | -------: | ---------: | --------------: |
| baseline |         0 | 0.701 |     0.827 |  0.779 | 0.802 |    0.893 |      0.387 |           0.823 |
| round0   |        20 | 0.764 |     0.848 |  0.808 | 0.828 |    0.930 |      0.547 |           0.814 |
| round1   |        35 | 0.811 |     0.865 |  0.865 | 0.865 |    0.938 |      0.597 |           0.896 |
| round2   |        50 | 0.814 |     0.865 |  0.865 | 0.865 |    0.951 |      0.591 |           0.900 |
| round3   |        65 | 0.812 |     0.863 |  0.846 | 0.854 |    0.946 |      0.613 |           0.878 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng   | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa        | ID ảnh bất định tiêu biểu và vì sao model phân vân                  |
| ------ | ---------------------------------: | ------------------------------------------------ | ------------------------------------------------------------------- |
| round1 |                                 15 | giữ nguyên 56, chỉnh 4, đổi lớp 2, thêm 6, xóa 7 | d19_217.jpg , conf_score thấp, công thức uncertain = 1 - conf_score |
| round2 |                                 15 | giữ nguyên 45, chỉnh 0, đổi lớp 1, thêm 3, xóa 5 | d19_025.jpg ,conf_score thấp, công thức uncertain = 1 - conf_score  |
| round2 |                                 15 | giữ nguyên 28, chỉnh 1, đổi lớp 1, thêm 0, xóa 2 |                                                                     |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  So với model gốc `baseline` (0 ảnh train, mAP50 = 0.701, F1 = 0.802), quá trình Active Learning qua 3 vòng (65 ảnh train) giúp hiệu năng cải thiện rõ rệt trên toàn bộ chỉ số: **mAP50 tăng +0.111 (từ 0.701 lên 0.812, tương đương +15,8%)**, **F1 tăng +0.052 (lên 0.854)** và **Recall tăng mạnh +0.067 (từ 0.779 lên 0.846)**. Xét theo từng lớp ở `round3`:
  - `car`: AP50 tăng từ **0.893 → 0.946** (+0.053), đạt đỉnh **0.951** ở `round2`.
  - `truck`: AP50 tăng từ **0.387 → 0.613** (+0.226, tăng trưởng tương đối **+58,4%**).
  - `pedestrian`: AP50 tăng từ **0.823 → 0.878** (+0.055), đạt đỉnh **0.900** ở `round2`.
  - Đáng chú ý, hiệu năng tổng thể tăng nhanh từ `round0` (0.764) lên `round1` (0.811), đạt đỉnh ở `round2` (mAP50 = 0.814, F1 = 0.865) và có dấu hiệu bão hòa nhẹ ở `round3` (mAP50 = 0.812) do số lượng box lớp `pedestrian` và `car` trong 15 ảnh mới ít hơn hoặc có độ nhiễu nhẹ làm giảm Recall của hai lớp này.

- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** Lớp **`truck`** (+0.226 AP50, từ 0.387 lên 0.613). Nguyên nhân là bộ trọng số COCO ban đầu thường nhầm lẫn các dòng xe tải thùng nhỏ, xe bán tải (pickup) hoặc xe van trong góc nhìn camera hành trình với `car`, hoặc dự đoán trùng lặp cả hai nhãn trên cùng một xe. Khi được bổ sung dữ liệu gán nhãn chuẩn theo guideline qua các vòng, model phân tách ranh giới hình học giữa `truck` và `car` tốt hơn hẳn.
  - **Kém nhất:** Vẫn là lớp **`truck`** (AP50 chỉ đạt 0.613 ở `round3`, thấp hơn nhiều so với `car` 0.946 và `pedestrian` 0.878). Nguyên nhân chính đến từ sự **mất cân bằng dữ liệu nghiêm trọng**: trong tập test chỉ có 9 box `truck` (so với 84 box `car`), đồng thời hình dáng các loại xe thuộc nhóm `truck` (xe tải thùng, xe bán tải, đầu xe bị che khuất) rất đa dạng nên với 65 ảnh train, model vẫn dễ nhầm sang `car` ở những góc chụp chỉ thấy phần đầu hoặc đuôi xe.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  d19_071- nhận nhầm truck trước mắt là car. Vì cấu tạo khá giống car nên model đã gán nhầm

- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - **20 ảnh vòng 0 (chọn ngẫu nhiên theo `seed 42`):** Mang tính phân bố đều theo thời gian ghi hình, bao gồm nhiều khung hình đường thoáng, ít phương tiện (như `d19_049.jpg`, `d19_106.jpg`, `d19_160.jpg` chỉ có 1–2 chiếc `car` rõ nét ở giữa làn đường). Các ảnh này giúp model học nhanh đặc trưng cơ bản của lớp `car` nhưng ít mang lại thông tin mới ở các vòng sau.
  - **Ảnh do Active Learning chọn ở vòng 1–3 (dựa trên độ bất định $1 - \text{conf\_score}$):** Tập trung mạnh vào các **tình huống giao thông phức tạp và nhiều đối tượng biên (hard examples)**, cụ thể là các ngã tư đông đúc (`d19_024.jpg`, `d19_253.jpg`, `d19_272.jpg`, `d19_280.jpg`), các khung hình có nhiều xe xếp chồng/che khuất nhau, người đi bộ/người đi xe đạp ở vỉa hè, vùng ngược sáng hoặc bóng râm tối, và các dòng xe tải/bán tải dễ gây phân vân giữa `car` và `truck`. Nhờ ưu tiên gán nhãn nhóm ảnh này, model cải thiện mạnh Recall và AP50 của lớp thiểu số chỉ với 15 ảnh mỗi vòng.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - **Tính đại diện và độ khái quát hóa thấp:** Toàn bộ tập test chỉ gồm 30 khung hình trích xuất từ 3 đoạn video hành trình trong cùng điều kiện ánh sáng ban ngày, thời tiết khô ráo và góc camera cố định trên kính lái. Vì vậy, các chỉ số cao như mAP50 = 0.812 hay AP50 `car` = 0.946 chỉ phản ánh hiệu năng trên phân phối bối cảnh hẹp này, chưa đủ cơ sở để khẳng định model hoạt động ổn định trong các điều kiện khác (ban đêm, trời mưa, ngược sáng gắt hoặc đường cao tốc/đô thị đông đúc hơn).

- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - **Vòng dừng và lý do:** Tôi dừng ở **`round3`** (tổng 65 ảnh train), đồng thời ghi nhận **`round2`** (50 ảnh train) là mốc đạt hiệu năng cân bằng cao nhất (`mAP50 = 0.814`, `F1 = 0.865`). Lý do dừng lại ở vòng 3 là vì đường cong học tập đã cho thấy **dấu hiệu bão hòa**: từ vòng 0 → 1 mAP50 tăng mạnh +0.047 (0.764 → 0.811), nhưng sang vòng 2 chỉ tăng +0.003 (0.814) và đến vòng 3 lại giảm nhẹ về 0.812 (Recall giảm từ 0.865 xuống 0.846). Việc tiếp tục gán nhãn thêm theo tiêu chí bất định thuần túy trên tập dữ liệu hiện tại không còn mang lại bước nhảy rõ rệt về hiệu năng.
  - **Kế hoạch nếu có thêm hai giờ:**
    1. **Bổ sung dữ liệu có chủ đích (Targeted Sampling) cho lớp `truck`:** Thay vì chỉ lọc theo độ bất định chung trên toàn ảnh, tôi sẽ ưu tiên tìm và gán nhãn thêm các khung hình chứa xe tải, xe bán tải, xe van bị che khuất một phần để khắc phục điểm nghẽn lớn nhất của model (`AP50 truck` mới đạt 0.613) và giảm nhầm lẫn giữa `truck` với `car`.
    2. **Rà soát và làm sạch nhãn (Data-centric cleaning):** Kiểm tra lại toàn bộ nhãn đã gán qua 3 vòng—đặc biệt là các ca ranh giới giữa `car` và `truck` (như xe bán tải trong `d19_253.jpg`) và các đối tượng nhỏ sát mép ảnh (như người đi bộ ở rìa trái `d19_024.jpg`)—để loại bỏ nhiễu nhãn khiến `AP50 car` và `pedestrian` suy giảm nhẹ ở vòng 3.
    3. **Tinh chỉnh hậu xử lý (NMS & Confidence Threshold):** Phân tích đường cong Precision–Recall để chọn ngưỡng `conf` riêng cho từng lớp (thay vì dùng chung một ngưỡng mặc định) và điều chỉnh ngưỡng IoU của NMS nhằm loại bỏ hiện tượng dự đoán chồng lấn hai box (`car` + `truck`) trên cùng một chiếc xe như đã gặp ở `d19_024.jpg`.
