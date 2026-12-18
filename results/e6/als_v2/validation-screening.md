# Kết quả chạy ALS trên E4 Validation

**Implicit RAW, α = 1** đứng đầu theo NDCG@10 trong bảy cấu hình thử trên Validation. Recall@10 gấp **35,1 lần** trung bình Random.

| Mô hình | Recall@10 | NDCG@10 | Người dùng có ít nhất một gợi ý trúng | Độ phủ |
|---|---:|---:|---:|---:|
| Random, trung bình 50 seed | 0,00004381 | 0,00002210 | 3,54 | 100% |
| Popularity, lần kiểm tra cùng E4 | 0,00599201 | 0,00235274 | 459 | 100% |
| Implicit RAW, α = 1 | 0,00153691 | 0,00078712 | 141 | 38,63% |
| POS-BINARY, α = 1 | 0,00132838 | 0,00073466 | 122 | 33,79% |
| POS-BINARY, α = 10 | 0,00136807 | 0,00073250 | 141 | 33,79% |
| Implicit RAW, α = 10 | 0,00143139 | 0,00071273 | 133 | 38,63% |
| SIGNED, α = 1 | 0,00116328 | 0,00068110 | 108 | 38,63% |
| SIGNED, α = 10 | 0,00128716 | 0,00066365 | 127 | 38,63% |
| Explicit v1 | 0,00004478 | 0,00003396 | 5 | 38,63% |

Chênh lệch Recall@10 giữa Implicit RAW, α = 1 và Random là 0,00149310. Khoảng tin cậy 95% là [0,00119857, 0,00179593], tính bằng bootstrap theo cặp trên điểm từng người dùng. Baseline Random dùng điểm trung bình trên 50 seed của từng người.

Đánh giá Top-10 dùng 55.265 người có ít nhất một sản phẩm đạt 4 sao trên Validation. Độ phủ tính trên toàn bộ 73.221 người. Cả bảy trial đều đạt chín kiểm tra tính hợp lệ của danh sách gợi ý. Kết quả Explicit và hai mức α của RAW tái lập số liệu E6 v1 đến độ chính xác đã công bố.

Mỗi trial dùng rank 8, maxIter 5, regParam 0,05 và seed 42. E4 khớp cả 11 mã kiểm tra của bản local-v1. Spark chạy chế độ local[2], dùng PySpark 3.5.3, JDK 17 và Python 3.12.10. Hai bài kiểm thử tổng hợp trên Windows bị lỗi tiến trình Python worker. 33 bài kiểm thử còn lại đạt.

Thời lượng mỗi trial từ 93,0 đến 130,7 giây. Mã chạy ở commit `9176d06` của nhánh `codex/e5-e6-local`. Điểm từng người, log và khoảng tin cậy nằm cùng thư mục với báo cáo.

Đây là kết quả sàng lọc một seed trên Validation. Nhóm có thể dùng cấu hình dẫn đầu để kiểm tra độ ổn định qua seed và tuning trước khi khóa cấu hình cho Final Test.
