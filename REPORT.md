# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo.** Baseline dùng `yolo26n.pt` pretrained trên COCO, ánh xạ `person` sang `pedestrian`. Mỗi vòng train lại từ cùng weight trên toàn bộ nhãn train tích lũy đến vòng đó. Các vòng dùng 50 epoch, ảnh đầu vào 640, batch 8, `freeze=23`, AdamW với learning rate ban đầu 0,001 và seed train 19. [Cấu hình và weight của vòng cuối](results/round3/metrics.json)
- **Bộ test cố định.** Có 30 ảnh gốc 480 × 300, mỗi đoạn R04, R05 và R06 góp 10 ảnh. Tổng cộng có **94 box** gồm **82 `car`**, **4 `truck`** và **8 `pedestrian`**. Pool train gồm 258 ảnh từ bảy đoạn ghi khác. Commit `46cb0ca` chốt XML và SHA-256 trước commit `3baa240` đưa kết quả baseline và round0 vào lịch sử. Cả năm phase cùng dùng mã băm của bộ test đã chốt. [Danh sách ảnh](data/frames.csv) · [Nhãn test](labels/test.xml) · [SHA-256](labels/test.sha256)
- **20 ảnh round0.** Danh sách khớp với kết quả tái lập bằng `python tools/al.py init --seed 9`. Cách chọn này xáo ảnh trong từng đoạn ghi rồi lấy luân phiên để phủ cả bảy đoạn, mỗi đoạn 2–3 ảnh. Khoảng cách ngắn nhất giữa hai ảnh cùng đoạn trong danh sách là 4 giây, đạt yêu cầu tối thiểu 3 giây. Việc trải mẫu theo đoạn giúp tạo tập khởi đầu đa dạng hơn về cảnh và hạn chế chọn nhiều khung hình liền nhau. Round0 đã duyệt 20/20 ảnh, với 49 box `car`, 3 `truck` và 2 `pedestrian`. [Danh sách round0](selections/round0.txt) · [Nhãn round0](labels/round0.xml)
- **Quy ước bổ sung khi gán nhãn.** N/A cho quy ước riêng ngoài guideline. Một ca sát ngưỡng là `d19_078.jpg` ở round3. Ảnh có chói sáng, nhưng xe còn nhận ra được và box cao đúng 16 px (từ y = 140 đến y = 156), nên ảnh sau duyệt có một box `car`. Đây là ảnh có pre-label rỗng dù CSV ghi hai dự đoán ở ngưỡng chấm độ bất định 0,05. [Guideline](docs/GUIDELINE.md) · [Ảnh gốc](data/pool/images/d19_078.jpg) · [Nhãn round3](labels/round3.xml) · [Điểm chọn ảnh](results/round2/scores.csv)

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.580 | 0.765 | 0.798 | 0.781 | 0.861 | 0.059 | 0.819 |
| round0 | 20 | 0.575 | 0.857 | 0.766 | 0.809 | 0.920 | 0.030 | 0.776 |
| round1 | 35 | 0.599 | 0.863 | 0.872 | 0.868 | 0.944 | 0.025 | 0.827 |
| round2 | 50 | 0.615 | 0.854 | 0.872 | 0.863 | 0.935 | 0.067 | 0.844 |
| round3 | 65 | 0.643 | 0.872 | 0.872 | 0.872 | 0.938 | 0.125 | 0.865 |

AP50 tính theo thứ hạng confidence, ghép dự đoán với nhãn cùng lớp tại IoU ≥ 0,50. mAP50 lấy trung bình đều AP50 của ba lớp có nhãn test. Precision, Recall và F1 trong bảng gộp số đếm của ba lớp tại confidence ≥ 0,25. AP50 dùng cả dự đoán dưới 0,25, nên một lớp có thể có AP50 dương khi recall ở ngưỡng 0,25 bằng 0. Weight nộp lấy từ round3 và có SHA-256 khớp với metrics của vòng này. [Bảng do `tools/al.py summary` sinh](results/summary.md) · [Mã tính chỉ số](tools/core.py) · [Metrics round3](results/round3/metrics.json) · [Weight cuối](models/final.pt)

## 3. Từng vòng active learning

Model xếp ảnh chưa gán theo điểm bất định. Mỗi box có điểm `1 − |2c − 1|`, cao nhất ở confidence `c = 0,5`. Điểm ảnh bằng tổng điểm của tối đa ba box bất định nhất chia cho ba. Ảnh có 0 box ở ngưỡng 0,05 nhận điểm 0,5 và mỗi vòng lấy tối đa hai ảnh như vậy. Bộ chọn lọc các ảnh gần trùng hình hoặc cách ảnh đã chọn dưới 3 giây trong cùng đoạn ghi. Danh sách trong cả ba vòng khớp cột `selected_for` của CSV vòng trước. [Mã chọn ảnh](tools/core.py) · [Cách sinh pre-label](tools/train.py)

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 45 / 12 / 0 / 12 / 6 | `d19_207.jpg` đạt **0,9830**, cao nhất trong danh sách đã chọn. Bóng đổ, xe xa và các xe đỗ gần nhau bên phải có thể làm hình dạng khó tách. Sau duyệt có 2 box giữ, 1 chỉnh, 1 thêm và 1 xóa. [Điểm](results/round0/scores.csv) · [Ảnh](data/pool/images/d19_207.jpg) · [Thống kê](labels/round1.edits.json) |
| round2 | 15/15 | 27 / 2 / 1 / 13 / 1 | `d19_167.jpg` đạt **0,5919**. Vùng đường sáng gắt xen với bóng cây, còn các xe ở xa hiện nhỏ. Ảnh có 4 dự đoán ở ngưỡng 0,05 và 2 box trong pre-label. Sau duyệt giữ 2 box, bổ sung 2 `car` và 1 `truck`. [Điểm](results/round1/scores.csv) · [Ảnh](data/pool/images/d19_167.jpg) · [Thống kê](labels/round2.edits.json) |
| round3 | 15/15 | 16 / 3 / 0 / 4 / 3 | `d19_142.jpg` đạt **0,5377**, cao nhất trong danh sách đã chọn của vòng này. Xe trong vùng tối khó tách khỏi nền, còn vùng sáng bên mép phải dễ tạo box thừa. Từ 3 box gợi ý, ảnh sau duyệt giữ 1, chỉnh 1 và xóa 1. [Điểm](results/round2/scores.csv) · [Ảnh](data/pool/images/d19_142.jpg) · [Thống kê](labels/round3.edits.json) |

Ba vòng đã duyệt đủ **45/45 ảnh**. Trong 116 box gợi ý, 88 được giữ, 17 được chỉnh, 1 được đổi lớp và 10 bị xóa. Người gán bổ sung thêm **29 box**. Con số bổ sung cho thấy việc rà cả ảnh quan trọng, kể cả khi pre-label đã có nhiều box. Nhãn và thống kê của round1, round2 có commit riêng lần lượt là `3baa240` và `d89f4d3`. [Pre-label](prelabels/) · [Nhãn đã duyệt](labels/)

## 4. Phân tích

**So sánh với baseline COCO.** Round0 giảm nhẹ mAP50 từ 0,580 xuống 0,575. AP50 của `car` tăng, trong khi cả `truck` và `pedestrian` giảm. Qua ba vòng active learning, mAP50 tăng lần lượt lên 0,599, 0,615 và 0,643. So với baseline, round2 tăng **3,5 điểm phần trăm** mAP50 và round3 tăng **6,3 điểm phần trăm**. Bảng dưới dùng số chưa làm tròn từ metrics để tính chênh lệch. [Baseline](results/baseline/metrics.json) · [Round0](results/round0/metrics.json) · [Round2](results/round2/metrics.json) · [Round3](results/round3/metrics.json)

| Lớp | AP50 baseline | AP50 round2 | AP50 round3 | Chênh lệch round3 với baseline |
|---|---:|---:|---:|---:|
| `car` | 0,861 | 0,935 | 0,938 | +7,6 điểm % |
| `truck` | 0,059 | 0,067 | 0,125 | +6,6 điểm % |
| `pedestrian` | 0,819 | 0,844 | 0,865 | +4,6 điểm % |

- **`car` cải thiện nhiều nhất** so với baseline. Ở ngưỡng 0,25, số phát hiện đúng tăng từ 68/82 lên 77/82. Đây cũng là lớp có nhiều ví dụ train nhất, với 171/189 box tích lũy. AP50 của lớp đạt đỉnh 0,944 ở round1 rồi giảm về 0,938 ở round3, dù mAP50 chung vẫn tăng.
- **`truck` có AP50 thấp nhất.** Round3 có 0 TP, 2 FP và 4 FN trên lớp này ở ngưỡng 0,25. AP50 0,125 đến từ dự đoán ở confidence thấp hơn ngưỡng đó. Độ hiếm của lớp trong train (7/189 box), vật thể nhỏ và các ca khó phân biệt xe tải với pickup có thể góp phần vào kết quả này.
- **`pedestrian` có AP50 vòng cuối cao hơn baseline nhưng recall ở ngưỡng 0,25 giảm.** Baseline phát hiện đúng 6/8 người, còn round3 phát hiện đúng 5/8. AP50 cải thiện phản ánh chất lượng xếp hạng dự đoán trên nhiều ngưỡng confidence.

**Lỗi cụ thể của round3.** Tại confidence ≥ 0,25 và IoU ≥ 0,50, round3 có 82 TP, 12 FN và 12 FP trên bộ test.

| Loại lỗi | Ảnh và bằng chứng | Giả thuyết |
|---|---|---|
| Bỏ sót (FN) | [`d19_042.jpg`](data/test/images/d19_042.jpg) có hai box `truck` cao 18 px và 21 px. CSV chỉ ghi một dự đoán `car` bên trái ảnh, confidence 0,8215, IoU bằng 0 với cả hai box xe tải. | Hai xe tải ở xa, kích thước gần ngưỡng gán nhãn 16 px. Xe ở giữa ảnh còn lẫn vào vùng cây và các vật thể ven đường. |
| Nhận nhầm (FP) | [`d19_267.jpg`](data/test/images/d19_267.jpg) có 0 box test. Model dự đoán `car` với confidence 0,8453, bao quanh vùng thùng rác sát lề phải từ x = 384,5 đến x = 452,6. | Trong vùng tối, cụm thùng tạo thành một khối tối với các cạnh thẳng và mảng sáng nhỏ, có thể giống phần đuôi xe trong ảnh đường phố. |

Cả hai lỗi cũng xuất hiện ở round2. Các dự đoán trong bảng có thể đối chiếu theo ID ảnh. [Dự đoán round2](results/round2/test_predictions.csv) · [Dự đoán round3](results/round3/test_predictions.csv) · [Nhãn test chốt](labels/test.xml)

**Ảnh do model chọn khác round0 thế nào?** Round0 lấy đều từ bảy đoạn để tạo độ phủ ban đầu. Ảnh được chọn ở các vòng sau có các ca khó cụ thể, như dãy xe đỗ sát nhau ở `d19_177.jpg` (round1, bất định 0,8692) hay xe nhỏ trong cảnh chói sáng ở `d19_078.jpg` (round3, pre-label rỗng). Phân bố theo đoạn cũng tập trung hơn. Round3 lấy 15 ảnh từ bốn đoạn và chỉ bổ sung box `car`. Điều này cho thấy điểm bất định tìm được ảnh cần rà nhưng số mẫu mới cho lớp hiếm còn phụ thuộc vào pool và tiêu chí chọn. [Danh sách round0](selections/round0.txt) · [Danh sách round3](selections/round3.txt) · [Điểm chọn round1](results/round0/scores.csv)

## 5. Giới hạn

- **Quy mô và độ phủ của test.** 30 ảnh đến từ ba đoạn ghi, nên các ảnh cùng đoạn có thể tương quan về cảnh và ánh sáng. Với 4 box `truck` và 8 box `pedestrian`, một TP thêm hoặc bớt làm recall từng lớp thay đổi tương ứng 25 hoặc 12,5 điểm phần trăm. mAP50 ở đây mô tả hiệu năng trên bộ test này. Kết quả còn nhạy với chất lượng nhãn. Chẳng hạn, các xe có dáng thùng cao trong `d19_024.jpg` và `d19_253.jpg` được ghi là `car` trong XML chốt, trong khi mô tả của guideline nghiêng về `truck`. Đây là hai ca cần đối chiếu khi diễn giải AP50 thấp của lớp xe tải. Các số liệu trong báo cáo dùng nguyên bộ test đã chốt. [Nhãn test](labels/test.xml) · [Guideline](docs/GUIDELINE.md) · [Ảnh d19_024](data/test/images/d19_024.jpg) · [Ảnh d19_253](data/test/images/d19_253.jpg)
- **Giới hạn của so sánh qua các vòng.** Mỗi lượt vừa đổi cách chọn ảnh so với round0 vừa tăng lượng nhãn train. Một lần chạy cho mỗi phase và thiếu đối chứng ngẫu nhiên có cùng số ảnh khiến mức tăng quan sát được chưa thể quy riêng cho chiến lược bất định.
- **Điểm dừng và hai giờ bổ sung.** Quy trình của kit kết thúc ở round3 tự chọn. Đến điểm dừng đã duyệt đủ 65 ảnh train, đánh giá model trên test chốt và lưu weight cuối. Với thêm hai giờ, tôi sẽ dành khoảng 20 phút rà các ca ranh giới `car`–`truck` trong tập train, 45 phút gán một lô ảnh lấy ngẫu nhiên từ cùng pool còn lại sau round0, 35 phút train đối chứng với 35 ảnh tích lũy bằng đúng cấu hình round1, và 20 phút đối chiếu AP50 từng lớp. Hai nhánh dùng cùng 20 ảnh khởi đầu, cùng ngân sách thêm 15 ảnh và cùng bộ test đã chốt để so sánh cách chọn ảnh.
