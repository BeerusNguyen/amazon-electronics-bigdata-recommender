# ALS v2 — Kiểm tra độc lập kết quả E5/E6 Final Test

Final Test ngày 15/12/2026 đã hoàn tất trên E4 Main 5% user, seed chia mẫu 42, giữ chính sách Earliest. **Implicit ALS v2 vượt Random. Popularity đạt Recall@10 và NDCG@10 cao nhất trong bốn phương án Final Test, với độ phủ 100%.**

## Kết quả đã đối chiếu

| Phương án | Recall@10 | NDCG@10 | User có ≥1 hit | Độ phủ user |
| --- | ---: | ---: | ---: | ---: |
| Random, trung bình 50 seed | 0.00004639 | 0.00002259 | 3.58 | 100% |
| Implicit ALS RAW α=1 | 0.00207328 | 0.00112573 | 190 | 38.58% |
| Implicit ALS + Popularity fallback | 0.00760742 | 0.00490201 | 559 | 100% |
| Popularity | 0.00857710 | 0.00593588 | 617 | 100% |

Độ phủ tính trên **75.009 target users**. Recall và NDCG là trung bình theo **55.347 user có ít nhất một mục tiêu relevant**, có tính điểm 0 cho user thuộc tập này mà không nhận gợi ý. Relevant là rating từ 4 trở lên và chưa xuất hiện trong history. Validation dùng Train. Test dùng Train + Validation. [Bảng Final Test đầy đủ](../results/e6/als_v2/final-comparison.csv)

Recall của ALS v2 gấp **44,7 lần** Random mean. Chênh lệch ALS v2 − Random là 0.00202689 về Recall (CI 95% [0.00169963, 0.00237051]) và 0.00110314 về NDCG (CI 95% [0.00091247, 0.00130163]). Chênh lệch Hybrid − Popularity là −0.00096968 về Recall (CI 95% [−0.00144737, −0.00051058]) và −0.00103388 về NDCG (CI 95% [−0.00137428, −0.00069834]). Khoảng tin cậy dùng 10.000 lượt bootstrap theo cặp user; đối với Random, điểm trung bình 50 seed của mỗi user được giữ cố định trong các lượt lấy mẫu. [Bảng chênh lệch và CI](../results/e6/als_v2/final-comparison.csv)

Explicit ALS v1 có Recall@10 0.00001807, NDCG@10 0.00000644 và 1 user hit trong lần chạy lịch sử. V2 thay đổi đồng thời chế độ feedback, rank và số vòng lặp. So sánh hai phiên bản đo kết quả của toàn bộ cấu hình. [Bảng E6 v1](../results/e6/model_comparison.csv)

## Chọn cấu hình trên Validation

Vòng screening so sánh encoding và α. Lưới sau đó gồm 12 cấu hình của **Implicit RAW α=1 tại seed 42**, trong đó tái sử dụng một kết quả RAW từ screening. Tiêu chí chọn là NDCG@10 rồi Recall@10. Cấu hình khóa trước Test là **rank 16, maxIter 10, regParam 0.05, seed 42**. Kiểm tra seed 42, 7 và 2026 đều dùng Validation; điểm NDCG@10 lần lượt là 0.00102688, 0.00082951 và 0.00095907. Final Test dùng một seed ALS duy nhất. [Screening lịch sử](../results/e6/als_v2/validation-screening.md) · [Cấu hình khóa](../results/e6/als_v2/locked-validation.json) · [Kết quả ba seed](../results/e6/als_v2/seed-summary.json)

## POS-BINARY và Hybrid theo nhóm

Trong 73.221 Validation target users, **28.287** có tương tác để fit RAW và **24.740** còn ít nhất một rating ≥4 để fit POS-BINARY. **3.547** user mất toàn bộ tương tác dùng để fit. Độ phủ gợi ý ghi nhận tương ứng là 38,63% và 33,79%. Đây là số user có trong dữ liệu fit và độ phủ quan sát được. Kết quả còn lưu không có bảng `model.userFactors` để kiểm lại độc lập số factor. [Audit đầu vào và độ phủ](../results/e6/als_v2/audit.json)

| Số tương tác trong Train + Validation | Target users | Scored users | Hybrid Recall@10 | Popularity Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 46.073 | 32.914 | 0.009306 | 0.009306 |
| 1–2 | 15.753 | 11.775 | 0.005000 | 0.008351 |
| 3–5 | 6.677 | 5.277 | 0.004801 | 0.006497 |
| 6+ | 6.506 | 5.381 | 0.005675 | 0.006654 |

Từng danh sách Top-10 của nhóm 0 tương tác trùng Popularity cả sản phẩm lẫn thứ hạng. Cả ba nhóm có lịch sử dùng kết quả ALS trong Hybrid và có Recall/NDCG thấp hơn Popularity. Đây là so sánh mô tả trên Test; kết quả theo nhóm không xác định nguyên nhân của chênh lệch. Nếu đánh giá chính sách Hybrid khác, chọn trên Validation và đánh giá trên một holdout mới. [CSV theo nhóm](../results/e6/als_v2/hybrid-by-activity.csv)

## Tái lập kiểm tra

Final Test producer `f56c6af64c46baeb5b510af3761b61546d9b606a`, Python 3.12.10, PySpark 3.5.3, Spark `local[2]`. Chạy lệnh sau trong checkout của nhánh `codex/e5-e6-local`, với `$sourceRoot` trỏ vào checkout giữ dữ liệu và các kết quả ngày 15/12.

```powershell
python -m scripts.audit_als_final_test `
  --data-dir "$sourceRoot/data/processed/e4" `
  --final-dir "$sourceRoot/output/als_final_20261215" `
  --validation-dir "$sourceRoot/output/als_validation_20261215" `
  --out results/e6/als_v2
```

Script chạy lại phép chấm điểm từ danh sách gợi ý đã lưu, đối chiếu 11 tệp E4 với bản kê local-v1, kiểm tra thứ tự thời gian và các cặp trùng, đối chiếu điểm từng user, xác nhận chín bộ đếm vi phạm bằng 0 cho ALS, Hybrid và Popularity, và tính lại CI từ các vector đã lưu. Random được đối chiếu từ 50 dòng theo seed và điểm đã lưu theo user. Lần audit này không fit lại ALS hoặc sinh lại danh sách Random. File JSON ghi SHA-256 của dữ liệu, log và các artifact nguồn; file Parquet từng user và log gốc giữ ở thư mục kết quả local. [Script](../scripts/audit_als_final_test.py) · [Audit JSON](../results/e6/als_v2/audit.json)

Kiểm thử Windows ban đầu có 33 pass và 2 lỗi Python worker ở hai test Spark. Hai fixture chuyển sang nạp pandas qua Arrow để đưa đầu vào lên JVM; các assertion về cohort và parity được giữ nguyên. Sau sửa, bộ E5/E6 có 35 pass trên Windows với Python 3.12.10, PySpark 3.5.3 và JDK 17. Linux/WSL2 chưa được chạy trong lần kiểm tra này.

Toàn bộ bộ test trên Windows có 55 pass, 1 skip và 4 lỗi Python worker ở `tests/test_t33_samples.py`. T33 nằm ngoài phạm vi audit E5/E6.

```powershell
python -m pytest -q -p no:cacheprovider tests/test_e5_models.py tests/test_e6_metrics.py tests/test_e6_spark_parity.py --tb=short
```

## Bàn giao E7

[Bản Word tổng hợp cho nhóm](reports/Tong_hop_thay_doi_E5_E6_v2_va_ban_giao_E7.docx) và [lưới Validation đầy đủ](../results/e6/als_v2/ranked-validation.json) ghi lại các thay đổi và số liệu local.

Cấu hình E7 dùng cùng tham số từ [lần khóa trên Validation](../results/e6/als_v2/locked-validation.json). Chạy trên snapshot E4 gốc, theo cấu hình tài nguyên small. Kết quả đối chiếu local của Implicit RAW là Recall@10 0,00178582 và NDCG@10 0,00102688.

```powershell
python deployment/gcp/submit.py e5 --e5-action run-all --phase validation --profile small --config configs/e5_implicit_v2.json --label exp=e7-als-v2
```

### Kết quả E7 trên Dataproc

Batch `e7-als-v2-validation-20261218-123635` hoàn tất với trạng thái **SUCCEEDED**. Cả 11 đối tượng E4 trên GCS khớp kích thước và MD5 của snapshot đã kiểm tra. Batch chạy từ commit `e6eb0a8` với runtime 2.2.94 và cấu hình small 12 vCPU. Tổng thời gian là **588.6 giây**, bao gồm 86.8 giây chờ. Dataproc báo xấp xỉ **1.6491 DCU-giờ**.

| Mô hình trên Validation | Recall@10 local | Recall@10 GCP | NDCG@10 local | NDCG@10 GCP |
| --- | ---: | ---: | ---: | ---: |
| Implicit ALS RAW | 0,00178582 | 0,00178582 | 0,00102688 | 0,00102688 |
| Popularity | 0,00599201 | 0,00599201 | 0,00235274 | 0,00235274 |
| ALS + Popularity fallback | — | 0,00548778 | — | 0,00245825 |

Recall và NDCG của ALS RAW trùng kết quả local. Popularity trùng đến sai số dấu phẩy động. Độ phủ ALS RAW là 38,63% ở cả hai môi trường. Hai lần chạy chấm cùng 55.265 người có sản phẩm liên quan trên 73.221 người mục tiêu. Cột local của Hybrid để trống vì lưới local lưu kết quả ALS thuần cho cấu hình khóa.

[Bảng so sánh](../results/e6/als_v2/e7-validation-comparison.csv) · [Hồ sơ batch](../results/gcp/runs/e7-als-v2-validation-20261218-123635.json) · [Kiểm tra đầu vào GCS](../results/gcp/uploads/e7-als-v2-validation-20261218-123635-input-preflight.json)
