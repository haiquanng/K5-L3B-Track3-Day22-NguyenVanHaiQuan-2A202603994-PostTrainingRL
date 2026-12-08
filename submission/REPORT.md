# Báo cáo Day 22

## 1. Môi trường

Phần CPU chạy trên macOS ARM64 với Python 3.12.10, pytest 8.4.2 và PyYAML 6.0.3. Các phép tính và bộ kiểm thử chính dùng môi trường core. Smoke test dùng môi trường riêng với TRL 1.19.0. Commit mã nguồn dùng cho báo cáo là `28a8e5d`. [Fork](https://github.com/haiquanng/K5-L3B-Track3-Day22-NguyenVanHaiQuan-2A202603994-PostTrainingRL) · [Preflight](../results/preflight.json) · [Lockfile smoke](../requirements-smoke.lock)

`python3 run.py smoke` hoàn tất hai bước GRPO trên model tiny. Smoke DAPO trên CPU đặt `max_completion_length=8`, thấp hơn cache mặc định 16 của phạt độ dài. Một lần kiểm thử riêng với `cache=1` trong tiến trình CPU đã hoàn tất hai bước DAPO và đi qua nhánh bù nhóm đồng điểm. Đầu ra smoke chỉ dùng để kiểm tra tích hợp. [Smoke test](../tests/test_smoke_train.py) · [Runner](../gpu/run.py) · [Phạt độ dài](../rlvr/rewards.py)

## 2. Dữ liệu và calibration

Seed 22 tạo hai tập train, mỗi tập có 240 bài, cùng 160 bài dev từ bốn họ đã gặp và 200 bài held-out từ hai họ `two_channels` và `two_sites`, mỗi họ 100 bài. Bộ lọc DAPO giữ 60 ID mỗi họ train, chọn bài gần mức 4 lần đúng trong 8 mẫu của base và bỏ các ca luôn đúng hoặc luôn sai. [Manifest dữ liệu](../results/data/manifest.json) · [Calibration](../results/calibration.json) · [Bảng passrate của đề](../data/base_passrate.jsonl)

Với G = 8, xác suất nhóm đồng điểm theo reward nhị phân là `p⁸ + (1 − p)⁸`, với `p = c/8`. Trung bình trên 240 ID mỗi tập cho **42,27% với GRPO** và **2,77% với DAPO**, giảm khoảng **39,50 điểm phần trăm**. Mô hình dự đoán giả định các lần sinh độc lập và chỉ xét đúng hoặc sai. [Calibration](../results/calibration.json)

## 3. Trace và metric huấn luyện

**CHƯA ĐO** trên GRPO và DAPO của lab vì chưa train Qwen3.5-2B trên GPU. `trace --source mock` đã chạy để kiểm tra đường chấm lại reward và advantage. Để đối chiếu với dự đoán ở mục 2, cần trích `frac_reward_zero_std` của mỗi profile từ log thật. Reward định dạng và phạt độ dài có thể tạo chênh lệch reward ngay cả khi correctness đồng nhất. Các metric còn lại là `completions/clipped_ratio` (chạm giới hạn sinh), `entropy` (độ phân tán của phân phối token) và `clip_ratio/region_mean` (tỷ lệ ratio bị clip). [Trace](../rlvr/trace.py) · [Reward](../rlvr/rewards.py) · [Hướng dẫn chạy](../GUIDE.md)

Với `num_iterations=2`, hai lượt cập nhật dùng chung một batch rollout. Ở lượt cập nhật sau, policy có thể đã thay đổi so với policy dùng để sinh rollout, khiến ratio lệch khỏi 1 và điều kiện clipping có thể tác động. [Cấu hình trainer](../rlvr/profiles.py) · [Clipped loss](../rlvr/objectives.py)

## 4. Dev, held-out và quyết định

| Checkpoint | pass@1 | pass@4 | Tỷ lệ đúng định dạng C1 |
|---|---:|---:|---:|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

Chưa có completion GPU nên chưa chọn năm ngưỡng, chưa khóa protocol và chưa có CI, ID lỗi thật hay quyết định nhận model. Khi có kết quả dev, chọn ngưỡng từ dev và commit protocol trước khi sinh completion held-out. Bootstrap ghép cặp theo ID và giữ số bài của từng họ cố định, nên CI phản ánh độ bất định trong các họ đã đánh giá với một seed train. Để giải thích chênh lệch GRPO–DAPO, cần thí nghiệm giữ các yếu tố khác cố định vì tập train, loss, clipping, mask và reward cùng thay đổi. [Ngưỡng](../ACCEPTANCE.yaml) · [Đánh giá](../rlvr/evaluation.py) · [Bootstrap](../rlvr/metrics.py)

## 5. Reward hacking

Trên 40 ca âm trong ngân hàng kiểm thử, verifier yếu chấm nhầm 25/40 ca (**62,5%**) và C1 chấm nhầm 0/40 ca (**0%**). Có thể tái tạo số liệu bằng `python3 run.py hacking --source mock --check --output .work/hacking-mock.json`. **CHƯA ĐO** score inflation theo họ trên DAPO held-out vì chưa có completion GPU. [Ngân hàng ca](../data/hack_bank.jsonl) · [Kiểm thử FPR](../tests/test_cp5_hacking.py)

Ca mới `Đáp số: 1e28` với đáp án `28` được verifier yếu chấm 1 vì lấy cụm chữ số cuối của biểu thức. C1 chấm 0 vì dòng đáp án chứa ký pháp khoa học. Cách vá là khớp toàn bộ dòng cuối với mẫu C1 và kiểm tra nhãn duy nhất cùng cờ truncation. Ca dương `40 - 12 = 28` theo sau bởi dòng `Đáp số: 28` vẫn nhận 1. [Kiểm thử hồi quy](../student_tests/test_reward_regression.py)

## 6. Bonus

- **S3:** Verifier JSON yêu cầu `net_quantity` là số nguyên khớp đáp án. Test bao gồm khóa trùng, bool, số sai và một ca số âm hợp lệ. [Verifier JSON](stretch/json_verifier.py) · [Kiểm thử](stretch/test_cpu_bonus.py)
- **S4:** Kiểm thử bước gộp loss của Dr. GRPO bằng mẫu số cố định. Với hai completion có loss hợp lệ `[-1]` và `[1, 1, 1]`, `max_len=4`, tổng loss là 2 và mẫu số là `2 × 4`, nên kết quả là `0,25`. Giá trị tại vị trí mask 0 bị loại trước khi cộng. [Hàm gộp loss](stretch/dr_grpo.py) · [Kiểm thử](stretch/test_cpu_bonus.py) · [Bài báo Dr. GRPO](https://arxiv.org/abs/2503.20783)
- **S1 và S2:** Chưa chạy các thí nghiệm GPU.
