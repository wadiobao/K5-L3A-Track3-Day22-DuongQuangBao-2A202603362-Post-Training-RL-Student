# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Dev (160 prompt, 4 mẫu thường mỗi checkpoint): pass@1 base 0.5547, GRPO 0.9828, DAPO 0.9953; pass@4 lần lượt 0.8125, 1.0000, 1.0000. CI 95% paired bootstrap cho Δ pass@1 so với base: GRPO [0.3844, 0.4719], DAPO [0.3969, 0.4828]. Đặt threshold trước held-out: Δ pass@1 ≥ 0.10, cận dưới CI > 0.10, Δ pass@4 ≥ 0.05, format rate ≥ 0.98, mức giảm tối đa mỗi họ ≤ 0.05; các giá trị nhằm yêu cầu cải thiện đáng kể, vững qua bootstrap, định dạng đáng tin và không suy giảm đáng kể theo họ bài. Held-out (200 prompt, 4 mẫu thường mỗi checkpoint): pass@1 base 0.5325, GRPO 0.9500, DAPO 0.9788; pass@4 lần lượt 0.8600, 0.9950, 0.9950. CI 95% Δ pass@1: GRPO [0.3788, 0.4563], DAPO [0.4100, 0.4825]; Δ pass@4 của cả hai là 0.1350, CI [0.0900, 0.1850]. DAPO đạt các threshold, quyết định `ACCEPT_DAPO`. Nguồn: `results/dev.json`, `results/metrics.json`, bootstrap 2000 vòng seed 2209. Lỗi base cụ thể trên held-out: `two_channels-0000` trả 615 thay vì 619 (`results/metrics.json`, failures_by_family). Giới hạn CI: bootstrap phân tầng theo 2 họ held-out không đảm bảo tổng quát hóa cho mọi dạng bài. So sánh base/GRPO/DAPO không cô lập riêng thuật toán vì checkpoint cũng khác nhau về quá trình cập nhật và các thành phần objective. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.
