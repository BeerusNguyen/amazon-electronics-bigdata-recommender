# T33 Sample Builder cho E8

T33 dùng module `src/benchmark/t33/` (bản đầu của NguyenVanNguyen, đã chỉnh trên nhánh `feature/e7-gcp` ngày 2026-11-29). Module này **không sửa E4** và không tái tạo lại kết quả E4 main/pilot. E4 main dùng quy tắc `earliest`; T33 đọc `ratings_enriched` của E3, vốn đã giữ một dòng cho mỗi cặp user–item theo quy tắc `latest`.

Vì vậy, kết quả T33 không được trình bày như thể cùng một split với E4/E5. Manifest của từng mẫu ghi rõ quy tắc này.

## Thay đổi so với bản đầu (và lý do)

| Thay đổi | Lý do |
| --- | --- |
| Lấy mẫu theo **user** (giữ toàn bộ lịch sử của user được chọn), giống E4, thay cho lấy mẫu từng cặp | Đo trên `ratings_enriched` ở mức ~2M: lấy theo cặp làm số rating/user giảm từ 2,09 còn 1,20, user có ≥5 rating từ 8,0% còn 0,67%, và tỷ lệ user Validation đã có trong Train từ 38,5% còn 14,4%. Lấy theo user giữ đúng hình dạng dữ liệu đầy đủ (2,09; 8,03%; 38,6%). Nếu lấy theo cặp, tỷ lệ warm user thay đổi theo kích thước mẫu nên benchmark so sánh dữ liệu khác nhau chứ không chỉ khối lượng khác nhau. |
| Chọn mẫu bằng ngưỡng hash `pmod(xxhash64(user_id, seed), 1,000,000) < threshold`, bỏ `row_number()` toàn cục | `Window.orderBy` không có `partitionBy` dồn toàn bộ dữ liệu vào **một partition** (đã kiểm tra physical plan: `SinglePartition`). Lọc theo ngưỡng chạy phân tán và vẫn lồng nhau (2M ⊂ 5M ⊂ 10M). Kích thước là gần đúng (thường lệch < 0,5%); số thực tế ghi trong manifest. `--sampling-unit pair` vẫn có để đối chiếu. |
| ID map: sort phân tán + `zipWithIndex` thay cho `row_number()` toàn cục | Cùng lý do (một partition). Kết quả vẫn sắp theo ID tăng dần, chỉ số liên tục 0…n−1, kiểu int32, giống E4 và qua được `validate_spark_id_maps` của E5. |
| Layout giống E4: `train.parquet`, `validation.parquet`, `test.parquet`, `audit/<phase>/{user,item}_id_map.parquet` | E5 (`run_e5 --data-dir`) đọc được mẫu T33 mà không cần sửa, nên `submit.py e5` chạy thẳng trên mẫu và ghi batch ID, tài nguyên thực tế, thời gian khởi động/chạy, DCU. |
| Chạy trên Dataproc bằng `deployment/gcp/submit.py t33-build` / `t33-validate` | Nhánh đầu dùng `get_spark()` cũ, luôn ép `local[*]`: trên Dataproc job sẽ chỉ chạy trên driver. Nhánh này đã có bản sửa `get_spark()` của E7. |
| Manifest ghi thêm `sampling_unit`, `sampling_threshold`, `target_is_approximate`, `actual_vs_target_pct`, `build_seconds`, `layout`; `--code-commit` do `submit.py` truyền vào | Batch Dataproc không có `.git`, nên `git_commit()` sẽ trả về `unknown`. `build_seconds` cho phần ETL của T33. |
| `--include-full`: ghi thêm toàn bộ dữ liệu thành `t33_full` | Ticket T33: "Full nếu đủ tài nguyên". |

## Điều kiện trước khi chạy

- `ratings_enriched` là Parquet có các cột `user_id`, `product_id`, `rating`, `timestamp`, đã upload lên `gs://<BUCKET>/processed/ratings_enriched/v1/`.
- `.env` có `GCP_PROJECT_ID`, `GCS_BUCKET`, `GCP_SERVICE_ACCOUNT` (xem `docs/gcp_setup.md`).
- `--targets` là số **unique user–item pair sau deduplication** (tổng Train + Validation + Test), gần đúng vì giữ nguyên user.
- Dùng cùng resource profile, tham số mô hình và seed cho các lượt benchmark muốn so sánh.

## Tạo và kiểm tra mẫu trên Dataproc

```powershell
python deployment/gcp/submit.py upload "<thư mục ratings_enriched>" processed/ratings_enriched/v1
python deployment/gcp/submit.py t33-build --out processed/benchmark/t33-v1 --targets 2000000 5000000 10000000 --include-full
python deployment/gcp/submit.py t33-validate --dataset processed/benchmark/t33-v1/t33_2m
```

Kết quả:

```text
gs://<BUCKET>/processed/benchmark/t33-v1/t33_2m/
├── train.parquet/  validation.parquet/  test.parquet/
├── audit/
│   ├── validation/{user,item}_id_map.parquet/
│   ├── test/{user,item}_id_map.parquet/
│   └── rating_distribution/        (do validator ghi)
├── manifest.json                   (builder)
└── validation.json                 (validator)
```

## Chạy E5 trên mẫu (T33, T34)

```powershell
python deployment/gcp/submit.py e5 --data processed/benchmark/t33-v1/t33_2m --label exp=t33
python deployment/gcp/submit.py e5 --data processed/benchmark/t33-v1/t33_5m --profile large --label exp=t34
```

Mỗi lượt ghi vào `results/gcp/runs/<run_id>.json`: input version (từ `manifest.json`), commit, tài nguyên thực tế (`spark_resources.json`), thời gian khởi động/chạy, thời gian từng giai đoạn E5 (Popularity, ALS train, generation, metrics) và DCU-hours.

`run_scaling.py` (bản đầu) vẫn giữ để chạy một workload Python tùy ý, nhưng không dùng cho E5 vì `submit.py` đã ghi đủ thông tin T33–T35.

## Quy tắc so sánh

- `latest` phù hợp với `ratings_enriched` hiện có. Không trộn ngầm với `earliest` trong một thí nghiệm.
- Muốn dùng `earliest` để so sánh với E4 cần source có toàn bộ lịch sử rating, không phải output E3 đã chọn latest. Builder yêu cầu cờ `--source-has-full-history` khi chọn rule này.
- T33, T34 và T35 ghi riêng resource configuration, Dataproc batch ID, phạm vi runtime và nguồn Billing. Không tự suy diễn chi phí khi chưa có dữ liệu billing.
