# Phản tư (reflection) Day 22

## 1. Nhóm zero-std

Với `p̂ = 0,95` và `G = 8`, xác suất cả nhóm cùng đúng hoặc cùng sai là `0,95⁸ + 0,05⁸ ≈ 66,34%`. Khi reward đồng nhất, trừ trung bình nhóm cho advantage bằng 0 ở mọi mẫu. Với `beta = 0` và không có hạng loss bổ sung, nhóm đó đóng góp gradient bằng 0. Trong run GPU, `frac_reward_zero_std` trung bình 5 bước đầu là 35,00% với GRPO và 2,50% với DAPO. Đến 5 bước cuối, cả hai đều là 100%. Bài tính 66,34% áp dụng cho một xác suất cố định. Log gộp các bài có độ khó khác nhau và dùng reward tổng của policy qua từng giai đoạn train. [Manifest run GPU](../results/own/manifest.json) · [Hàm xác suất](../rlvr/data.py) · [Hàm advantage](../rlvr/objectives.py)

## 2. Đóng góp của định dạng và tính đúng

Tính `P(đúng | đạt C1)` bằng số completion được C1 chấm đúng chia cho số parse được định dạng C1, tính cả greedy. Trên dev, Base đạt 442/795 (55,60%), GRPO 791/798 (99,12%) và DAPO 799/800 (99,88%). Trên held-out, ba tỷ lệ lần lượt là 538/996 (54,02%), 975/1.000 (97,50%) và 980/999 (98,10%). Tỷ lệ đạt định dạng held-out từ Base đến DAPO tăng 0,30 điểm phần trăm. Mức tăng chủ yếu đến từ độ chính xác số học trong các mẫu đã đúng định dạng. Cách tính giữ ca bị cắt trong mẫu số nếu parse được C1, vì evaluator vẫn tính ca này vào tỷ lệ định dạng và correctness chấm 0. [Completion dev](../results/own/dev.jsonl) · [Completion held-out](../results/own/heldout.jsonl) · [Hàm chấm](../rlvr/evaluation.py)

## 3. pass@1 và pass@4

pass@1 đo cơ hội đúng khi lấy một mẫu, còn pass@4 đo cơ hội có ít nhất một mẫu đúng trong bốn mẫu. Ví dụ, trên hai bài, số mẫu đúng `[4, 0]` trên bốn lần sinh mỗi bài cho pass@1 và pass@4 cùng bằng 0,5. Một checkpoint có `[1, 1]` cho pass@1 bằng 0,25 và pass@4 bằng 1,0. Trên dev, hai adapter cùng đạt 100% pass@4 dù DAPO hơn GRPO 1,25 điểm phần trăm pass@1. Trên held-out, thứ hạng theo điểm ước lượng giống nhau cho cả hai metric, DAPO đứng trước GRPO rồi Base. Entropy trung bình log train trong 5 bước cuối là 0,0108 với DAPO và 0,0463 với GRPO. Đa dạng token có thể giúp sinh thêm cách giải, nhưng các giá trị entropy train riêng lẻ chưa giải thích được thứ hạng khi đánh giá. [Kết quả dev](../results/dev.json) · [Kết quả held-out](../results/metrics.json) · [Manifest run GPU, `last5`](../results/own/manifest.json)

## 4. CI, sai số chuẩn và cỡ mẫu

CI 95% của chênh lệch pass@1 DAPO trừ GRPO trên held-out là từ −0,50 đến +1,88 điểm phần trăm, **có chứa 0**. Trên dev, CI là từ +0,31 đến +2,19 điểm phần trăm. Với 200 bài held-out, độ lệch chuẩn mẫu của chênh lệch `c/4` theo cặp là 0,08839, cho sai số chuẩn gần đúng `s_D/√200 = 0,00625`, tức 0,625 điểm phần trăm, khi coi các bài độc lập và gộp hai họ. Để lập kế hoạch cho một tập khó hơn, lấy giả định tham khảo mỗi model có một kết quả Bernoulli trên mỗi bài, xác suất đúng gần 0,5 và hai model độc lập trong mỗi cặp. Khi đó `Var(D) ≈ 0,5` và cần khoảng `ceil(1,96² × 0,5 / 0,03²) = 2.135` bài để biên sai số 95% xấp xỉ 3 điểm phần trăm. [Kết quả dev](../results/dev.json) · [Kết quả held-out](../results/metrics.json) · [Completion held-out](../results/own/heldout.jsonl)

## 5. Thí nghiệm đối chứng

So sánh GRPO và DAPO cho biết khác biệt giữa hai cấu hình đầy đủ. Để đo riêng Clip-Higher, chạy cặp GRPO cùng tập train, seed, verifier, ngân sách và decoding. Chỉ đổi cận clip trên từ 0,20 sang 0,28. So trên dev bằng chênh lệch pass@1 ghép cặp, cùng entropy và `clip_ratio/region_mean` để xem cơ chế. [Cấu hình GRPO](../rlvr/profiles.py) · [Ablation Clip-Higher](../configs/ablation/clip_higher.yaml)

## 6. Dấu hiệu reward hacking

Theo dõi FPR của verifier yếu trên ngân hàng ca âm và khoảng cách pass@1 giữa verifier yếu và C1 theo từng họ. Verifier yếu chấm nhầm 25/40 ca âm trong ngân hàng. Trong run DAPO held-out, chênh lệch giữa hai cách chấm là 0 ở cả hai họ, mỗi họ có 400 mẫu thường. Nếu reward train tăng đồng thời khoảng cách giữa hai cách chấm nới rộng, kiểm tra raw completion để xem model có đang lặp số ở phần phiếu hoặc sinh biểu thức sai dạng. Điểm reward phản ánh quy tắc chấm đang dùng, nên cần xem accuracy C1 và các mẫu lỗi bên cạnh nó. [Kết quả reward hacking](../results/hacking.json) · [Ca hồi quy](../student_tests/test_reward_regression.py)

## 7. Khi dùng RLVR, SFT hoặc DPO

- **RLVR** phù hợp với tính tồn kho ròng khi hệ thống nhập xuất cho phép tính đáp án và kiểm tra định dạng tự động. Tín hiệu là điểm kiểm chứng trên từng completion.
- **SFT** phù hợp khi cần học cách lập phiếu kiểm kê theo quy trình công ty và đã có các cặp đầu vào–đầu ra mẫu được duyệt.
- **DPO** phù hợp khi nhiều bản giải trình sai lệch kiểm kê đều hợp lệ nhưng người duyệt thích bản rõ ràng, súc tích hơn. Tín hiệu là cặp câu trả lời được ưu tiên và bị xếp sau cho cùng đầu vào.

## Khai báo AI

Codex đọc đặc tả, triển khai mã và test CPU, chạy các lệnh kiểm tra, soạn báo cáo và câu trả lời phản tư. Người học chạy notebook dev và held-out trên Kaggle. Codex kiểm tra hai ZIP, chấm lại rollout và dev, chọn năm ngưỡng từ dev và commit protocol trước held-out. Sau khi có lượt chạy held-out, Codex chấm raw completion theo protocol đã khóa, đo FPR và score inflation rồi đối chiếu kết quả bằng `check CP4 --with-own`, `check CP5 --with-own` và `evaluate.py`. [Báo cáo](REPORT.md) · [Protocol](../results/protocol.json) · [Kết quả held-out](../results/metrics.json) · [Kết quả tự chấm](../results/score_public.json)
