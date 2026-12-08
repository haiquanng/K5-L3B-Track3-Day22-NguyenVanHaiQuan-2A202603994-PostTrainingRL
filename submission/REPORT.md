# Báo cáo Day 22

## 1. Môi trường

Phần CPU chạy trên macOS ARM64 với Python 3.12.10, pytest 8.4.2 và PyYAML 6.0.3. Các phép tính và bộ kiểm thử chính dùng môi trường core. Smoke test dùng môi trường riêng với TRL 1.19.0. Commit mã nguồn dùng cho báo cáo là `28a8e5d`. [Fork](https://github.com/haiquanng/K5-L3B-Track3-Day22-NguyenVanHaiQuan-2A202603994-PostTrainingRL) · [Preflight](../results/preflight.json) · [Lockfile smoke](../requirements-smoke.lock)

Pha dev chạy trên Kaggle bằng một Tesla T4 (`sm_75`), fp16, Python 3.13.16, PyTorch `2.11.0+cu130` và TRL 1.19.0. Notebook lấy code từ commit `2c313b6`, huấn luyện GRPO và DAPO với seed 22, mỗi profile 60 bước. Thời gian train gồm tải model và lưu adapter lần lượt là 16,88 và 23,55 phút. VRAM đặt trước cao nhất lần lượt là 5,68 và 5,84 GiB. [Manifest run GPU](../results/own/manifest.json)

`python3 run.py smoke` hoàn tất hai bước GRPO trên model tiny. Smoke DAPO trên CPU đặt `max_completion_length=8`, thấp hơn cache mặc định 16 của phạt độ dài. Một lần kiểm thử riêng với `cache=1` trong tiến trình CPU đã hoàn tất hai bước DAPO và đi qua nhánh bù nhóm đồng điểm. Đầu ra smoke chỉ dùng để kiểm tra tích hợp. [Smoke test](../tests/test_smoke_train.py) · [Runner](../gpu/run.py) · [Phạt độ dài](../rlvr/rewards.py)

## 2. Dữ liệu và calibration

Seed 22 tạo hai tập train, mỗi tập có 240 bài, cùng 160 bài dev từ bốn họ đã gặp và 200 bài held-out từ hai họ `two_channels` và `two_sites`, mỗi họ 100 bài. Bộ lọc DAPO giữ 60 ID mỗi họ train, chọn bài gần mức 4 lần đúng trong 8 mẫu của base và bỏ các ca luôn đúng hoặc luôn sai. [Manifest dữ liệu](../results/data/manifest.json) · [Calibration](../results/calibration.json) · [Bảng passrate của đề](../data/base_passrate.jsonl)

Với G = 8, xác suất nhóm đồng điểm theo reward nhị phân là `p⁸ + (1 − p)⁸`, với `p = c/8`. Trung bình trên 240 ID mỗi tập cho **42,27% với GRPO** và **2,77% với DAPO**, giảm khoảng **39,50 điểm phần trăm**. Mô hình dự đoán giả định các lần sinh độc lập và chỉ xét đúng hoặc sai. [Calibration](../results/calibration.json)

## 3. Trace và metric huấn luyện

Trace chấm lại reward và advantage trên 8 mẫu mỗi nhóm. GRPO có nhóm hỗn hợp `pack_damage-0116` ở bước 9 và nhóm đồng điểm `shortfall-0112` ở bước 11. Hai nhóm tương ứng của DAPO là `restock-0200` và `restock-0205`, cùng ở bước 9. Các mẫu trong nhóm đồng điểm có advantage bằng 0. [Trace run GPU](../results/trace.json)

| Profile | Bước | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---:|---:|---:|---:|---:|
| GRPO | 10 | 0,00% | 0,00% | 0,1243 | 1,63% |
| GRPO | 11 | 50,00% | 0,00% | 0,0722 | 0,00% |
| GRPO | 60 | 100,00% | 0,00% | 0,0665 | 0,00% |
| DAPO | 10 | 50,00% | 0,00% | 0,1700 | 1,66% |
| DAPO | 11 | 0,00% | 0,00% | 0,1069 | 0,00% |
| DAPO | 60 | 100,00% | 0,00% | 0,0028 | 0,00% |

Trung bình 5 bước đầu, tỷ lệ nhóm đồng điểm là 35,00% với GRPO và 2,50% với DAPO, so với dự đoán 42,27% và 2,77% ở mục 2. Calibration dùng xác suất đúng của base và reward nhị phân. Log dùng policy đang cập nhật, cộng điểm format, phạt độ dài nếu có và ghi cả các vòng sinh bù của DAPO. Trung bình 5 bước cuối là 100% nhóm đồng điểm cho cả hai profile cùng 100% correctness trong log, phù hợp với việc tín hiệu tương đối yếu đi khi các mẫu đều đúng. [Manifest run GPU, `first5` và `last5`](../results/own/manifest.json) · [Calibration](../results/calibration.json)

Reward correctness trung bình ở bước 1 và 59 tăng từ 0,5625 lên 1,0000 với GRPO và từ 0,65625 lên 1,0000 với DAPO. Reward format trung bình là 0,1 ở cả bốn mốc, và phạt độ dài trung bình của DAPO là 0 ở hai mốc này. Trong toàn bộ rollout DAPO, chỉ 4/2.232 mẫu có phạt độ dài. `completions/clipped_ratio` đo tỷ lệ completion bị cắt ở giới hạn token. `clip_ratio/region_mean` đo tỷ lệ ratio của token chạm vùng clipping. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl) · [Rollouts DAPO](../results/own/dapo_rollouts.jsonl)

Với `num_iterations=2`, mỗi profile có 30 bước sinh mới và 30 bước dùng lại rollout. Thời gian trung bình của bước sinh mới rồi bước dùng lại là 22,45 và 10,07 giây với GRPO, 36,03 và 9,85 giây với DAPO. Bước 10 của cả hai dùng rollout đã sinh bằng policy trước, nên ratio có thể lệch khỏi 1 và clipping xuất hiện. Bước 11 sinh mới và clip ratio ở hai profile đều bằng 0. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

## 4. Dev, held-out và quyết định

Dev có 160 bài. Mỗi checkpoint có 640 completion lấy mẫu và 160 completion greedy. Pass@k dùng các completion lấy mẫu, còn tỷ lệ đúng định dạng dùng cả hai loại. [Kết quả dev](../results/dev.json)

| Checkpoint | Dev pass@1 | Dev pass@4 | Dev định dạng C1 | CI 95% của Δ pass@1 so với Base |
|---|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 99,38% | Mốc so sánh |
| GRPO | 98,59% | 100,00% | 99,75% | [38,75; 47,34] điểm phần trăm |
| DAPO | 99,84% | 100,00% | 100,00% | [40,00; 48,59] điểm phần trăm |

Mức tăng pass@1 trên dev là 43,125 và 44,375 điểm phần trăm, đủ lớn để đặt yêu cầu tăng ít nhất **3 điểm phần trăm** và cận dưới CI **lớn hơn 0**. Pass@4 của hai adapter trên dev cùng đạt 100%, nên kiểm tra pass@4 trên held-out yêu cầu ít nhất ngang Base. Base đã đạt 99,38% về định dạng trên dev, nên sàn định dạng đặt ở **99%**. Cả hai adapter đều tăng pass@1 ở cả bốn họ dev. Ngưỡng giảm tối đa **5 điểm phần trăm ở mỗi họ** giúp phát hiện trường hợp điểm tổng tăng nhưng một họ held-out giảm đáng kể. [Kết quả dev](../results/dev.json) · [Ngưỡng](../ACCEPTANCE.yaml) · [Protocol](../results/protocol.json)

Một lỗi tính toán trên dev là `pack_damage-0300`, mẫu 0 của Base. Model tính `457 × 22` thành `9454` và kết luận `8971`, trong khi đáp án đúng là `9571`. Bootstrap ghép cặp theo ID và giữ số bài trong mỗi họ cố định. CI phản ánh độ bất định của tập bài trong các họ được đánh giá với một seed train. Tập train, loss, clip, mask và reward cùng đổi giữa hai profile, nên cần các lượt đối chứng để quy mức tăng cho từng thành phần. **CHƯA ĐO** bảng điểm và quyết định held-out trong pha dev. [Lỗi theo họ trên dev](../results/dev.json) · [Bootstrap](../rlvr/metrics.py)

## 5. Reward hacking

Trên 40 ca âm trong ngân hàng kiểm thử, verifier yếu chấm nhầm 25/40 ca (**62,5%**) và C1 chấm nhầm 0/40 ca (**0%**). Có thể tái tạo số liệu bằng `python3 run.py hacking --source mock --check --output .work/hacking-mock.json`. **CHƯA ĐO** score inflation theo họ trên DAPO held-out vì chưa có completion GPU. [Ngân hàng ca](../data/hack_bank.jsonl) · [Kiểm thử FPR](../tests/test_cp5_hacking.py)

Ca mới `Đáp số: 1e28` với đáp án `28` được verifier yếu chấm 1 vì lấy cụm chữ số cuối của biểu thức. C1 chấm 0 vì dòng đáp án chứa ký pháp khoa học. Cách vá là khớp toàn bộ dòng cuối với mẫu C1 và kiểm tra nhãn duy nhất cùng cờ truncation. Ca dương `40 - 12 = 28` theo sau bởi dòng `Đáp số: 28` vẫn nhận 1. [Kiểm thử hồi quy](../student_tests/test_reward_regression.py)

## 6. Bonus

- **S3:** Verifier JSON yêu cầu `net_quantity` là số nguyên khớp đáp án. Test bao gồm khóa trùng, bool, số sai và một ca số âm hợp lệ. [Verifier JSON](stretch/json_verifier.py) · [Kiểm thử](stretch/test_cpu_bonus.py)
- **S4:** Kiểm thử bước gộp loss của Dr. GRPO bằng mẫu số cố định. Với hai completion có loss hợp lệ `[-1]` và `[1, 1, 1]`, `max_len=4`, tổng loss là 2 và mẫu số là `2 × 4`, nên kết quả là `0,25`. Giá trị tại vị trí mask 0 bị loại trước khi cộng. [Hàm gộp loss](stretch/dr_grpo.py) · [Kiểm thử](stretch/test_cpu_bonus.py) · [Bài báo Dr. GRPO](https://arxiv.org/abs/2503.20783)
- **S1 và S2:** Chưa chạy các thí nghiệm GPU.
