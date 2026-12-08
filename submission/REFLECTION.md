# Phản tư (reflection) Day 22

## 1. Nhóm zero-std

Với `p̂ = 0,95` và `G = 8`, xác suất cả nhóm cùng đúng hoặc cùng sai là `0,95⁸ + 0,05⁸ ≈ 66,34%`. Khi reward đồng nhất, trừ trung bình nhóm cho advantage bằng 0 ở mọi mẫu. Với `beta = 0` và không có hạng loss bổ sung, nhóm đó đóng góp gradient bằng 0. **CHƯA ĐO** để so sánh với `frac_reward_zero_std` của run GPU. [Hàm xác suất](../rlvr/data.py) · [Hàm advantage](../rlvr/objectives.py)

## 2. Đóng góp của định dạng và tính đúng

Trên cùng tập completion, đếm số ca được C1 chấm đúng rồi chia cho số ca parse được định dạng C1 để tính `P(đúng | đạt C1)`. Giữ ca bị cắt trong mẫu số nếu parse được định dạng, vì thước đo format trong evaluator vẫn tính ca đó và verifier correctness chấm 0. Nếu mẫu số bằng 0, ghi tỷ lệ chưa xác định. Đối chiếu tỷ lệ có điều kiện với tỷ lệ đạt format giữa các checkpoint để xem mức tăng đến từ đâu. **CHƯA ĐO** vì chưa có completion GPU. [Hàm chấm](../rlvr/evaluation.py) · [Verifier](../rlvr/verifiers.py)

## 3. pass@1 và pass@4

pass@1 đo cơ hội đúng khi lấy một mẫu, còn pass@4 đo cơ hội có ít nhất một mẫu đúng trong bốn mẫu. Ví dụ, trên hai bài, số mẫu đúng `[4, 0]` trên bốn lần sinh mỗi bài cho pass@1 và pass@4 cùng bằng 0,5. Một checkpoint có `[1, 1]` cho pass@1 bằng 0,25 và pass@4 bằng 1,0. Entropy cao hơn có thể giúp sinh nhiều cách giải, nhưng cũng có thể tăng mẫu sai. **CHƯA ĐO** entropy và thứ hạng checkpoint của run GPU. [pass@k](../rlvr/metrics.py)

## 4. CI, sai số chuẩn và cỡ mẫu

**CHƯA ĐO** CI 95% của DAPO trừ GRPO. Nếu `D` là chênh lệch điểm theo từng bài, ước lượng độ lệch chuẩn mẫu của `D` là `s_D` thì sai số chuẩn gần đúng là `s_D/√200`, giả sử các bài độc lập. Để tính tham khảo, dùng một kết quả Bernoulli cho mỗi model trên mỗi bài, xác suất đúng gần 0,5 và hai model độc lập trong mỗi cặp. Khi đó `Var(D) ≈ 0,5`, sai số chuẩn khoảng 5 điểm phần trăm, và cần khoảng `ceil(1,96² × 0,5 / 0,03²) = 2.135` bài để biên sai số 95% xấp xỉ 3 điểm phần trăm. Khi có dev, có thể thay giả định này bằng phương sai của chênh lệch `c/4` theo từng cặp bài để lên kế hoạch. [Kích thước held-out](../results/data/manifest.json) · [Bootstrap](../rlvr/metrics.py)

## 5. Thí nghiệm đối chứng

So sánh GRPO và DAPO cho biết khác biệt giữa hai cấu hình đầy đủ. Để đo riêng Clip-Higher, chạy cặp GRPO cùng tập train, seed, verifier, ngân sách và decoding. Chỉ đổi cận clip trên từ 0,20 sang 0,28. So trên dev bằng chênh lệch pass@1 ghép cặp, cùng entropy và `clip_ratio/region_mean` để xem cơ chế. [Cấu hình GRPO](../rlvr/profiles.py) · [Ablation Clip-Higher](../configs/ablation/clip_higher.yaml)

## 6. Dấu hiệu reward hacking

Theo dõi FPR của verifier yếu trên ngân hàng ca âm và khoảng cách pass@1 giữa verifier yếu và C1 theo từng họ. Nếu reward train tăng đồng thời khoảng cách giữa hai cách chấm nới rộng, kiểm tra raw completion để xem model có đang lặp số ở phần phiếu hoặc sinh biểu thức sai dạng. Điểm reward phản ánh quy tắc chấm đang dùng, nên cần xem accuracy C1 và các mẫu lỗi bên cạnh nó. [Phép đo](../rlvr/hacking.py) · [Ca hồi quy](../student_tests/test_reward_regression.py)

## 7. Khi dùng RLVR, SFT hoặc DPO

- **RLVR** phù hợp với tính tồn kho ròng khi hệ thống nhập xuất cho phép tính đáp án và kiểm tra định dạng tự động. Tín hiệu là điểm kiểm chứng trên từng completion.
- **SFT** phù hợp khi cần học cách lập phiếu kiểm kê theo quy trình công ty và đã có các cặp đầu vào–đầu ra mẫu được duyệt.
- **DPO** phù hợp khi nhiều bản giải trình sai lệch kiểm kê đều hợp lệ nhưng người duyệt thích bản rõ ràng, súc tích hơn. Tín hiệu là cặp câu trả lời được ưu tiên và bị xếp sau cho cùng đầu vào.

## Khai báo AI

Codex đọc đặc tả, triển khai mã và test CPU, chạy kiểm tra và soạn nội dung báo cáo cùng các câu trả lời phản tư. Phần bằng chứng được kiểm bằng `python3 run.py test`, `python3 run.py check CP0` đến `CP5`, bộ test trong `submission/stretch`, `evaluate.py` và `submit-check --cpu-only`. Kết quả calibration lấy từ tệp do `make-data` sinh. Kết quả cần run GPU được ghi `CHƯA ĐO`. [Báo cáo](REPORT.md) · [Kết quả tự chấm](../results/score_public.json)
