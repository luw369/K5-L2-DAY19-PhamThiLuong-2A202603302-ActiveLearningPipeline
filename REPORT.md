
# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`, trọng số pretrained trên COCO.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh, gồm 75 box `car`, 17 box `truck` và 10 box `pedestrian`, tổng cộng 102 box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng lệnh `python tools/al.py init --seed 42` để chọn ngẫu nhiên 20 ảnh từ pool. Sử dụng seed cố định để có thể tái lập danh sách ảnh. Tập ảnh này được dùng làm dữ liệu gán nhãn ban đầu để huấn luyện model.
- **Quy ước tôi tự thêm khi gán nhãn:** Không ghi nhận quy ước riêng ngoài hướng dẫn `docs/GUIDELINE.md`. Thực hiện gán nhãn theo đúng ba lớp `car`, `truck`, `pedestrian`, kiểm tra vị trí bounding box và class của từng đối tượng.

## 2. Kết quả từng phase

| Phase | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.582 | 0.786 | 0.755 | 0.770 | 0.899 | 0.299 | 0.549 |
| round0 | 20 | 0.583 | 0.802 | 0.755 | 0.778 | 0.931 | 0.406 | 0.414 |
| round1 | 35 | 0.625 | 0.776 | 0.814 | 0.794 | 0.924 | 0.468 | 0.481 |
| round2 | 50 | 0.659 | 0.769 | 0.814 | 0.790 | 0.915 | 0.469 | 0.593 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 54 / 10 / 1 / 12 / 12 | `d19_060.jpg` có điểm bất định cao nhất: 0.9921 trong `results/round0/scores.csv`. |
| round2 | 15/15 | 49 / 0 / 0 / 3 / 3 | `d19_286.jpg` có điểm bất định 0.8869 trong `results/round1/scores.csv` và được model chọn. |

Ở vòng 1, tôi kiểm tra nhãn model gợi ý và thực hiện giữ nguyên, chỉnh sửa, đổi lớp, bổ sung hoặc xóa bounding box khi cần thiết. Kết quả có 54 box giữ nguyên, 10 box chỉnh sửa, 1 box đổi lớp, 12 box thêm mới và 12 box bị xóa.

Ở vòng 2, tôi tiếp tục sử dụng danh sách ảnh và nhãn gợi ý do model lựa chọn từ vòng trước. Tôi kiểm tra và sửa nhãn trước khi sử dụng làm dữ liệu huấn luyện tiếp theo. Thống kê chỉnh sửa từ `labels/round2.edits.json` là 49 box giữ nguyên, không có box chỉnh hoặc đổi lớp, 3 box thêm mới và 3 box bị xóa. Cả hai vòng đều hoàn thành 15 ảnh được chọn.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau hai vòng active learning, số ảnh train tăng từ 0 lên 50 ảnh. mAP50 tăng từ 0.582 lên 0.659, tương đương tăng 0.077. Recall tăng từ 0.755 lên 0.814, trong khi Precision giảm nhẹ từ 0.786 xuống 0.769. F1 tăng từ 0.770 lên 0.790. Nhìn chung, model cải thiện khả năng phát hiện trên bộ test sau khi được huấn luyện với dữ liệu đã gán nhãn.

- **Lớp cải thiện nhiều nhất và lớp kém nhất:** Xét AP50, lớp truck cải thiện nhiều nhất so với baseline, từ 0.299 lên 0.469. Lớp pedestrian tăng từ 0.549 lên 0.593. Lớp car tăng từ 0.899 lên 0.915. Tuy nhiên, ở round2, truck vẫn là lớp có AP50 thấp nhất với 0.469. Nguyên nhân có thể do số lượng mẫu truck trong bộ test và dữ liệu huấn luyện còn hạn chế, đồng thời hình dạng của các phương tiện có thể tương đồng nhau. Riêng pedestrian có sự cải thiện rõ rệt sau hai vòng active learning.

- **Lỗi theo ID ảnh:** Theo `results/round2/metrics.json`, round2 có 6 false negative `car`, 8 false negative `truck` và 5 false negative `pedestrian`; có 17 false positive `car`, 6 false positive `truck` và 2 false positive `pedestrian`. Ví dụ bỏ sót: ở `d19_042.jpg`, model bỏ sót pedestrian có ground truth tại box `(367,132)-(381,165)`; ở `d19_253.jpg`, model bỏ sót hai pedestrian. Ví dụ nhận nhầm: ở `d19_024.jpg`, model dự đoán thêm một box `car` tại `(113.2,147.6)-(145.2,170.1)` nhưng không khớp vật trong ground truth. Các lỗi thường liên quan đến vật nhỏ, bị che hoặc box dự đoán có độ tin cậy thấp.

- **So sánh ảnh model chọn với ảnh vòng 0:** Vòng 0 sử dụng 20 ảnh được chọn ban đầu bằng seed 42. Từ vòng 1 và vòng 2, model lựa chọn ảnh dựa trên độ bất định của dự đoán, ưu tiên những ảnh có box với confidence gần 0.5 và các ảnh không có box dự đoán theo cơ chế tính điểm của bài lab. Model còn lọc các ảnh gần trùng nhau và các ảnh quá gần về thời gian trong cùng đoạn ghi. Vì vậy, ảnh ở các vòng sau được lựa chọn dựa trên mức độ model chưa chắc chắn thay vì chọn ngẫu nhiên như vòng 0.

## 5. Giới hạn

- **Giới hạn của bộ test:** Bộ test gồm 30 ảnh từ ba đoạn ghi nên phạm vi dữ liệu còn hạn chế, chưa đại diện đầy đủ cho tất cả điều kiện giao thông, góc nhìn, ánh sáng và khoảng cách quan sát. Vì vậy, kết quả đánh giá chỉ phản ánh khả năng phát hiện của model trên bộ test cố định này, chưa thể khẳng định model tổng quát tốt trên mọi dữ liệu giao thông thực tế.

- **Vòng dừng và kế hoạch nếu có thêm hai giờ:** Tôi dừng ở round2 sau khi hoàn thành hai vòng active learning theo yêu cầu bài lab. Sau hai vòng, dữ liệu huấn luyện tăng lên 50 ảnh và mAP50 đạt 0.659. Nếu có thêm hai giờ, tôi sẽ thực hiện vòng 3 với 14 ảnh model đã lựa chọn trong `selections/round3.txt`, kiểm tra và chỉnh sửa nhãn, huấn luyện lại model và đánh giá trên cùng bộ test cố định để xem hiệu quả có tiếp tục cải thiện hay không.
