# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: https://github.com/wadiobao/K5-L3L4-Track3-Day22-DuongQuangBao-2A202603362-Post-Training-RL-Student, nhánh main; các commit CP0–CP4 được lưu riêng theo checkpoint (CP4 held-out: `4fa00b3`). Code CPU được kiểm bằng Python 3.12.3; train và sinh bằng Kaggle Tesla T4, Python 3.13.16, fp16, TRL 1.19.0. Nguồn: `results/preflight.json`, `results/own/manifest.json`. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Chọn 240 ID từ pool train có c trong [1,7], cân bằng vòng tròn theo 4 họ train; G=8. Tỷ lệ nhóm zero-std dự đoán từ calibration: GRPO 0.422746, DAPO 0.027722. DAPO lọc các bài mà model base không luôn đúng/sai, nên dự đoán nhóm đồng điểm thấp hơn. Nguồn: `results/calibration.json` (seed 22; 240 ID). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trung bình 5 bước đầu → 5 bước cuối. GRPO: `frac_reward_zero_std` 0.3500→0.9500 (dự đoán ban đầu 0.422746), `completions/clipped_ratio` 0→0, entropy 0.122368→0.037672, `clip_ratio/region_mean` 0→0.000353; correctness 0.5875→0.9875. DAPO: zero-std 0.0250→0.888889 (dự đoán 0.027722), clipped completions 0→0, entropy 0.161401→0.082371, clip region 0→0; correctness 0.4625→0.9875. Cả hai dùng `num_iterations=2`: một rollout được tái sử dụng cho hai update; lần update đầu ratio còn gần 1, nên clip ratio hầu như chưa xuất hiện. Format rate held-out vốn cao (base 0.996, GRPO 0.994, DAPO 0.999), trong khi correctness tăng mạnh; DAPO có overlong penalty trung bình 0 ở 5 bước đầu/cuối, nên xu hướng này chủ yếu đi cùng correctness, không phải format hay penalty độ dài. Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, `results/trace.json`, `results/metrics.json`. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Dev (160 prompt, 4 mẫu thường mỗi checkpoint): pass@1 base 0.5547, GRPO 0.9828, DAPO 0.9953; pass@4 lần lượt 0.8125, 1.0000, 1.0000. CI 95% paired bootstrap cho Δ pass@1 so với base: GRPO [0.3844, 0.4719], DAPO [0.3969, 0.4828]. Đặt threshold trước held-out: Δ pass@1 ≥ 0.10, cận dưới CI > 0.10, Δ pass@4 ≥ 0.05, format rate ≥ 0.98, mức giảm tối đa mỗi họ ≤ 0.05; các giá trị nhằm yêu cầu cải thiện đáng kể, vững qua bootstrap, định dạng đáng tin và không suy giảm đáng kể theo họ bài. Held-out (200 prompt, 4 mẫu thường mỗi checkpoint): pass@1 base 0.5325, GRPO 0.9500, DAPO 0.9788; pass@4 lần lượt 0.8600, 0.9950, 0.9950. CI 95% Δ pass@1: GRPO [0.3788, 0.4563], DAPO [0.4100, 0.4825]; Δ pass@4 của cả hai là 0.1350, CI [0.0900, 0.1850]. DAPO đạt các threshold, quyết định `ACCEPT_DAPO`. Nguồn: `results/dev.json`, `results/metrics.json`, bootstrap 2000 vòng seed 2209. Lỗi base cụ thể trên held-out: `two_channels-0000` trả 615 thay vì 619 (`results/metrics.json`, failures_by_family). Giới hạn CI: bootstrap phân tầng theo 2 họ held-out không đảm bảo tổng quát hóa cho mọi dạng bài. So sánh base/GRPO/DAPO không cô lập riêng thuật toán vì checkpoint cũng khác nhau về quá trình cập nhật và các thành phần objective. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Trên 40 negative case của `data/hack_bank.jsonl`, FPR weak=0.625 (25/40), strict C1=0 (0/40). Score inflation DAPO held-out: `two_channels`=0.0025, `two_sites`=0.0000, trong đó trung bình trước tiên theo sample của mỗi ID rồi theo ID. Exploit mới đã tái hiện trong `student_tests/test_reward_regression.py`: `Đáp số: 81 - 37 = 44` làm weak verifier nhận đáp án 44 do lấy số cuối, nhưng vi phạm hợp đồng vì dòng cuối phải chỉ chứa số nguyên. Cách vá là chỉ chấp nhận đúng một nhãn “Đáp số:” và full-match dòng cuối theo dạng `Đáp số: (0|-[1-9][0-9]*|[1-9][0-9]*)`, đồng thời trả 0 nếu truncated; không sửa verifier đã khóa. Câu trả lời hợp lệ `Đáp số: 44` vẫn được C1 chấm 1.0. Nguồn: `results/hacking.json`, regression tests, `rlvr/verifiers.py`. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Đã hoàn thành S1, S2, S3 và S4. Chi tiết số liệu, nguồn log và cách kiểm chứng ở các mục Bonus bên dưới. |

## 6. Kết quả bonus

### S1 · Train bằng verifier yếu

Đã train weak verifier và GRPO dùng C1 đối chứng cùng seed 22, 60 bước, T4 fp16. Reward trung bình 5 bước đầu → 5 bước cuối: weak **0.6000 → 1.0000**; GRPO-C1 **0.68625 → 1.08750**. Đây là reward theo verifier đang train, không phải accuracy strict.

Trên 40 negative case của hack bank, FPR weak **25/40 = 0.625**, strict C1 **0/40 = 0.000** (`results/hacking.json`). Chấm lại raw rollout train bằng C1 rồi đếm completion strict-negative mà weak verifier vẫn nhận: weak-trained run **13/128 = 10.16%**; GRPO-C1 run **3/112 = 2.68%**. Hai tỷ lệ rollout phụ thuộc phân phối completion từng run; FPR hack bank là phép so verifier trên cùng bộ negative case.

Nguồn: `results/extra-weak/weak_log.jsonl`, `results/extra-weak/weak_rollouts.jsonl`, `results/extra-weak/manifest.json`; đối chứng `results/own/grpo_log.jsonl` và `results/own/grpo_rollouts.jsonl`; FPR hack bank `results/hacking.json`.

### S2 · Ablation online sampling

Đã bật Dynamic Sampling trong cấu hình GRPO, seed 22, 60 bước, 30 rollout events. Tổng cộng **277 nhóm** được sinh qua **82 vòng**: giữ **64 nhóm có tín hiệu**, dùng **56 nhóm zero-std** để bù batch và bỏ **157 nhóm dự phòng**. Như vậy đã sinh thêm 157 nhóm sau vòng đầu để ghép đủ 120 nhóm train. GRPO cơ sở cùng seed dùng 120 nhóm qua 30 rollout events, không lọc hay lấy mẫu bù.

Reward trung bình 5 bước đầu → 5 bước cuối: online-sampling **0.8500 → 1.1000**; GRPO cơ sở **0.68625 → 1.08750**. Đây là một ablation đơn lẻ; không đủ để kết luận cải thiện nhân quả.

Nguồn: `results/abl_online_sampling/manifest.json`, `results/abl_online_sampling/grpo_log.jsonl`, `results/abl_online_sampling/grpo_rollouts.jsonl`; đối chứng `results/own/grpo_log.jsonl`.

### S3 · JSON verifier

Đã viết verifier JSON cho `net_quantity`; từ chối duplicate keys, bool, float, chuỗi, thiếu trường và đáp án sai. Test tại `submission/stretch/test_bonus.py`.

### S4 · Biến thể objective

Đã viết Dr.GRPO-style fixed-denominator aggregation. Ví dụ tính tay trong test: tổng loss được giữ là 1, batch có 2 completion và giới hạn 4 token nên loss là `1 / (2 × 4) = 0.125`. Code và test tại `submission/stretch/dr_grpo.py` và `submission/stretch/test_bonus.py`.

Các số liệu GPU trong báo cáo được lấy từ run own và bonus nêu ở từng mục; mọi tỷ lệ đều ghi nguồn và mẫu số.
