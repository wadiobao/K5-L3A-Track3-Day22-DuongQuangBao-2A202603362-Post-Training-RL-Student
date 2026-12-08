"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (n, c, k)):
        raise ValueError("n, c, and k must be integers")
    if n < 1 or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("pass@k arguments are out of range")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("a, b, and families must have the same non-empty IDs")
    if any(not isinstance(task_id, str) or not task_id for task_id in a):
        raise ValueError("IDs must be non-empty strings")
    if any(not _finite_number(value) for value in a.values()) or any(
        not _finite_number(value) for value in b.values()
    ):
        raise ValueError("scores must be finite numbers")
    if any(not isinstance(family, str) or not family for family in families.values()):
        raise ValueError("family names must be non-empty strings")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters <= 0:
        raise ValueError("iters must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    ids_by_family = {}
    deltas = {task_id: a[task_id] - b[task_id] for task_id in a}
    for task_id in sorted(a):
        ids_by_family.setdefault(families[task_id], []).append(task_id)
    ordered_families = sorted(ids_by_family)

    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        draw = []
        for family in ordered_families:
            ids = ids_by_family[family]
            draw.extend(deltas[ids[rng.randrange(len(ids))]] for _ in ids)
        samples.append(sum(draw) / len(draw))
    samples.sort()
    lo_index = math.ceil(0.025 * iters) - 1
    hi_index = math.ceil(0.975 * iters) - 1
    mean_delta = sum(deltas.values()) / len(deltas)
    return mean_delta, samples[lo_index], samples[hi_index]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not rows:
        return {}
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list must be a non-empty list or tuple")
    if any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in k_list):
        raise ValueError("k values must be positive integers")
    if len(set(k_list)) != len(k_list):
        raise ValueError("k values must be unique")

    required = {"checkpoint", "family", "id", "sample_idx", "greedy", "correct",
                "formatted", "truncated", "length"}
    grouped = {}
    for row in rows:
        if not isinstance(row, dict) or not required <= row.keys():
            raise ValueError("row is missing required fields")
        for field in ("checkpoint", "family", "id"):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"{field} must be a non-empty string")
        for field in ("greedy", "formatted", "truncated"):
            if type(row[field]) is not bool:
                raise ValueError(f"{field} must be bool")
        if type(row["correct"]) is not int or row["correct"] not in (0, 1):
            raise ValueError("correct must be integer 0 or 1")
        for field in ("sample_idx", "length"):
            if isinstance(row[field], bool) or not isinstance(row[field], int) or row[field] < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        key = (row["checkpoint"], row["id"])
        entry = grouped.setdefault(key, {"family": row["family"], "rows": []})
        if entry["family"] != row["family"]:
            raise ValueError("an id cannot belong to multiple families in a checkpoint")
        entry["rows"].append(row)

    for entry in grouped.values():
        pair_rows = entry["rows"]
        sample_indices = [row["sample_idx"] for row in pair_rows]
        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError("sample_idx must be unique per checkpoint and id")
        ordinary = [row for row in pair_rows if not row["greedy"]]
        greedy = [row for row in pair_rows if row["greedy"]]
        if not ordinary or len(greedy) != 1:
            raise ValueError("each checkpoint and id needs ordinary samples and one greedy sample")
        if any(k > len(ordinary) for k in k_list):
            raise ValueError("k exceeds the number of ordinary samples")

    def summarize_subset(subset):
        by_id = {}
        for row in subset:
            by_id.setdefault(row["id"], []).append(row)
        ordinary_by_id = {
            task_id: [row for row in task_rows if not row["greedy"]]
            for task_id, task_rows in by_id.items()
        }
        all_rows = [row for task_rows in by_id.values() for row in task_rows]
        greedy_rows = [row for row in all_rows if row["greedy"]]
        summary = {
            f"pass_at_{k}": sum(
                pass_at_k(len(samples), sum(row["correct"] for row in samples), k)
                for samples in ordinary_by_id.values()
            ) / len(ordinary_by_id)
            for k in k_list
        }
        summary.update({
            "greedy_accuracy": sum(row["correct"] for row in greedy_rows) / len(greedy_rows),
            "format_rate": sum(row["formatted"] for row in all_rows) / len(all_rows),
            "truncation_rate": sum(row["truncated"] for row in all_rows) / len(all_rows),
            "mean_length": sum(row["length"] for row in all_rows) / len(all_rows),
        })
        return summary

    checkpoints = sorted({row["checkpoint"] for row in rows})
    result = {}
    for checkpoint in checkpoints:
        checkpoint_rows = [row for row in rows if row["checkpoint"] == checkpoint]
        summary = summarize_subset(checkpoint_rows)
        families = sorted({row["family"] for row in checkpoint_rows})
        summary["by_family"] = {
            family: summarize_subset([row for row in checkpoint_rows if row["family"] == family])
            for family in families
        }
        result[checkpoint] = summary
    return result
