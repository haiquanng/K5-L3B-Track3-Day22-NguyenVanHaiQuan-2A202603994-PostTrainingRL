# Phản tư (reflection) Day 22

## 1. Nhóm zero-std

Với `p̂ = 0,95` và `G = 8`, xác suất cả nhóm cùng đúng hoặc cùng sai là `0,95⁸ + 0,05⁸ ≈ 66,34%`. Khi reward đồng nhất, trừ trung bình nhóm cho advantage bằng 0 ở mọi mẫu. Với `beta = 0` và không có hạng loss bổ sung, nhóm đó đóng góp gradient bằng 0. Trong run GPU, `frac_reward_zero_std` trung bình 5 bước đầu là 35,00% với GRPO và 2,50% với DAPO. Đến 5 bước cuối, cả hai đều là 100%. Bài tính 66,34% áp dụng cho một xác suất cố định. Log gộp các bài có độ khó khác nhau và dùng reward tổng của policy qua từng giai đoạn train. [Manifest run GPU](../results/own/manifest.json) · [Hàm xác suất](../rlvr/data.py) · [Hàm advantage](../rlvr/objectives.py)

## 2. Đóng góp của định dạng và tính đúng

Trên dev, tính `P(đúng | đạt C1)` bằng số completion được C1 chấm đúng chia cho số parse được định dạng C1, tính cả greedy. Base đạt 442/795 (55,60%), GRPO 791/798 (99,12%) và DAPO 799/800 (99,88%). Tỷ lệ đạt định dạng chỉ tăng từ 795/800 của Base lên 800/800 của DAPO. Mức tăng chủ yếu đến từ độ chính xác số học trong các mẫu đã đúng định dạng. Cách tính giữ ca bị cắt trong mẫu số nếu parse được C1, vì evaluator vẫn tính ca này vào tỷ lệ định dạng và correctness chấm 0. [Completion dev](../results/own/dev.jsonl) · [Kết quả dev](../results/dev.json) · [Hàm chấm](../rlvr/evaluation.py)

## 3. pass@1 và pass@4

pass@1 đo cơ hội đúng khi lấy một mẫu, còn pass@4 đo cơ hội có ít nhất một mẫu đúng trong bốn mẫu. Ví dụ, trên hai bài, số mẫu đúng `[4, 0]` trên bốn lần sinh mỗi bài cho pass@1 và pass@4 cùng bằng 0,5. Một checkpoint có `[1, 1]` cho pass@1 bằng 0,25 và pass@4 bằng 1,0. Trên dev, DAPO hơn GRPO 1,25 điểm phần trăm pass@1 và cả hai đạt 100% pass@4. Entropy trung bình log train trong 5 bước cuối là 0,0108 với DAPO và 0,0463 với GRPO. Đa dạng token có thể giúp sinh thêm cách giải, nhưng các giá trị entropy train riêng lẻ chưa giải thích được thứ hạng trên dev. [Kết quả dev](../results/dev.json) · [Manifest run GPU, `last5`](../results/own/manifest.json) · [pass@k](../rlvr/metrics.py)

## 4. CI, sai số chuẩn và cỡ mẫu

CI 95% của chênh lệch pass@1 DAPO trừ GRPO trên dev là [0,31; 2,19] điểm phần trăm. Khoảng này nằm trên 0. **CHƯA ĐO** CI trên held-out. Nếu `D` là chênh lệch điểm theo từng bài, ước lượng độ lệch chuẩn mẫu của `D` là `s_D` thì sai số chuẩn gần đúng là `s_D/√200`, giả sử các bài độc lập. Để tính tham khảo, dùng một kết quả Bernoulli cho mỗi model trên mỗi bài, xác suất đúng gần 0,5 và hai model độc lập trong mỗi cặp. Khi đó `Var(D) ≈ 0,5`, sai số chuẩn khoảng 5 điểm phần trăm, và cần khoảng `ceil(1,96² × 0,5 / 0,03²) = 2.135` bài để biên sai số 95% xấp xỉ 3 điểm phần trăm. Có thể dùng phương sai của chênh lệch `c/4` đo trên từng cặp bài dev để lên kế hoạch nếu tập đánh giá tiếp theo có độ khó tương tự. [Kết quả dev](../results/dev.json) · [Kích thước held-out](../results/data/manifest.json) · [Bootstrap](../rlvr/metrics.py)

## 5. Thí nghiệm đối chứng

So sánh GRPO và DAPO cho biết khác biệt giữa hai cấu hình đầy đủ. Để đo riêng Clip-Higher, chạy cặp GRPO cùng tập train, seed, verifier, ngân sách và decoding. Chỉ đổi cận clip trên từ 0,20 sang 0,28. So trên dev bằng chênh lệch pass@1 ghép cặp, cùng entropy và `clip_ratio/region_mean` để xem cơ chế. [Cấu hình GRPO](../rlvr/profiles.py) · [Ablation Clip-Higher](../configs/ablation/clip_higher.yaml)

## 6. Dấu hiệu reward hacking

Theo dõi FPR của verifier yếu trên ngân hàng ca âm và khoảng cách pass@1 giữa verifier yếu và C1 theo từng họ. Nếu reward train tăng đồng thời khoảng cách giữa hai cách chấm nới rộng, kiểm tra raw completion để xem model có đang lặp số ở phần phiếu hoặc sinh biểu thức sai dạng. Điểm reward phản ánh quy tắc chấm đang dùng, nên cần xem accuracy C1 và các mẫu lỗi bên cạnh nó. [Phép đo](../rlvr/hacking.py) · [Ca hồi quy](../student_tests/test_reward_regression.py)

## 7. Khi dùng RLVR, SFT hoặc DPO

- **RLVR** phù hợp với tính tồn kho ròng khi hệ thống nhập xuất cho phép tính đáp án và kiểm tra định dạng tự động. Tín hiệu là điểm kiểm chứng trên từng completion.
- **SFT** phù hợp khi cần học cách lập phiếu kiểm kê theo quy trình công ty và đã có các cặp đầu vào–đầu ra mẫu được duyệt.
- **DPO** phù hợp khi nhiều bản giải trình sai lệch kiểm kê đều hợp lệ nhưng người duyệt thích bản rõ ràng, súc tích hơn. Tín hiệu là cặp câu trả lời được ưu tiên và bị xếp sau cho cùng đầu vào.

## Khai báo AI

Codex đọc đặc tả, triển khai mã và test CPU, chạy các lệnh kiểm tra, soạn báo cáo và câu trả lời phản tư. Người học chạy notebook pha dev trên Kaggle. Codex kiểm tra ZIP, chạy `check-run`, `trace`, `check CP3 --with-own` và `eval --source own --split dev`, sau đó đề xuất ngưỡng và khóa protocol dựa trên dev. Các mục về held-out được ghi `CHƯA ĐO` ở pha này. [Báo cáo](REPORT.md) · [Kết quả dev](../results/dev.json) · [Protocol](../results/protocol.json)
