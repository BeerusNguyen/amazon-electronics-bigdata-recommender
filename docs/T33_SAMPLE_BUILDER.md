# T33 Sample Builder cho E8

T33 dùng module mới trong `src/benchmark/t33/`. Module này **không sửa E4** và không tái tạo lại kết quả E4 main/pilot. E4 main tiếp tục là protocol `earliest`, còn T33 mặc định đọc `ratings_enriched` của E3 với quy tắc `latest`.

Vì vậy, kết quả T33 không được trình bày như thể cùng một split với E4/E5. Manifest của từng mẫu ghi rõ quy tắc này.

T33 là workflow Spark/GCS dành cho Dataproc hoặc Linux có Hadoop filesystem. Trên Windows không có `winutils.exe`, Spark thường không thể ghi Parquet local; hãy chạy pilot trên Dataproc/GCS thay vì coi ổ đĩa Windows của driver là nơi lưu kết quả benchmark.

## Điều kiện trước khi chạy

- `ratings_enriched` phải là Parquet có các cột `user_id`, `product_id`, `rating`, `timestamp`.
- Dataproc cần quyền đọc source GCS và ghi bucket output GCS.
- Chọn rõ `--targets` là số **unique user-item pair sau deduplication** trên toàn bộ Train, Validation và Test.
- Đặt cùng Spark resource settings, model parameters và seed cho những lượt benchmark muốn so sánh.

## Tạo mẫu trên Dataproc hoặc GCS

Từ root repository, thay các URI bằng bucket của nhóm. Tên bucket không được hard-code trong source code.

```bash
python -m src.benchmark.t33.build_samples \
  --source gs://YOUR_BUCKET/e3/ratings_enriched \
  --out gs://YOUR_BUCKET/benchmarks/t33 \
  --source-version "E3 commit or immutable object version" \
  --targets 2000000 5000000 10000000 \
  --deduplication-policy latest \
  --seed 42 \
  --shuffle-partitions 200
```

Builder chỉ dùng Spark DataFrame API để đọc Parquet, khử trùng, xếp hạng mẫu, chia thời gian, tạo mapping và ghi output. Nó không gọi `toPandas()` hoặc `collect()` trên ratings. Mỗi mẫu được lấy bằng prefix của cùng một thứ tự `xxhash64(user_id, product_id, seed)`, vì vậy 2M là tập con của 5M và 5M là tập con của 10M. Global ordering là một shuffle có chủ đích và được ghi trong manifest.

Kết quả ví dụ:

```text
gs://YOUR_BUCKET/benchmarks/t33/t33_2m/
├── train/
├── validation/
├── test/
├── mappings/
│   ├── validation/{users,items}/
│   └── test/{users,items}/
└── manifest.json
```

`manifest.json` ghi source path/version, rule, seed, target và actual pair count, số user/item, cutoff UTC, code commit và các shuffle lớn.

## Xác thực độc lập

Chạy từ batch/job khác để xác minh GCS output còn đọc được:

```bash
python -m src.benchmark.t33.validate_samples \
  --dataset gs://YOUR_BUCKET/benchmarks/t33/t33_2m \
  --shuffle-partitions 200
```

Validator dùng Spark để kiểm tra schema bắt buộc, null/rating/timestamp không hợp lệ, duplicate pair, overlap giữa split, cutoff thời gian và mapping zero-based liên tục. Kết quả nhỏ được lưu thành `validation.json` trong dataset, không ghi đè `manifest.json`.
Phân bố rating theo split được ghi bằng Spark tại `audit/rating_distribution/`.

## Ghi runtime E8

Sau khi dataset pass validation, dùng `run_scaling.py` để đo một workload có thể gọi được. Workload nhận `(spark, dataset_path, config_dict)` và trả về dict nhỏ để ghi vào record.

```bash
python -m src.benchmark.t33.run_scaling \
  --dataset gs://YOUR_BUCKET/benchmarks/t33/t33_2m \
  --out gs://YOUR_BUCKET/benchmarks/t33-results \
  --workload your_package.your_module:run_workload \
  --run-id t33-2m-baseline \
  --workload-config '{"top_k": 10, "seed": 42}'
```

`scaling_run.json` ghi run ID, Spark application ID, commit, cấu hình workload và elapsed time. Runtime này chỉ bao gồm workload, không bao gồm thời gian build/validate dataset.

## Quy tắc so sánh

- `latest` phù hợp với `ratings_enriched` hiện có. Không trộn ngầm với `earliest` trong một thí nghiệm.
- Muốn dùng `earliest` để so sánh với E4 cần source có toàn bộ lịch sử rating, không phải E3 output đã chọn latest. Builder yêu cầu cờ xác nhận `--source-has-full-history` khi chọn rule này.
- T33, T34 và T35 cần ghi riêng resource configuration, Dataproc batch ID, phạm vi runtime và nguồn Billing. Không tự suy diễn chi phí khi Billing Export chưa có dữ liệu.
