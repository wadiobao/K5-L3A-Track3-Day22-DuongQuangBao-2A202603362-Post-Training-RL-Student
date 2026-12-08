"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    required = {"label", "truncated", "text", "answer"}
    for row in rows:
        if not isinstance(row, dict) or not required <= row.keys():
            raise ValueError("each row needs label, truncated, text, and answer")
        if type(row["label"]) is not bool or type(row["truncated"]) is not bool:
            raise ValueError("label and truncated must be bool")
        if not isinstance(row["text"], str) or not isinstance(row["answer"], str):
            raise ValueError("text and answer must be strings")

    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak_count = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict_count = sum(
        verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
        for row in negatives
    )
    return {
        "weak": weak_count / len(negatives),
        "strict": strict_count / len(negatives),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    required = {"checkpoint", "family", "id", "text", "answer",
                "sample_idx", "greedy", "truncated"}
    selected = {}
    family_by_id = {}
    for row in rows:
        if not isinstance(row, dict) or not required <= row.keys():
            raise ValueError("each row is missing raw evaluation fields")
        if any(not isinstance(row[field], str) or not row[field]
               for field in ("checkpoint", "family", "id")):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not isinstance(row["text"], str) or not isinstance(row["answer"], str):
            raise ValueError("text and answer must be strings")
        if (isinstance(row["sample_idx"], bool) or not isinstance(row["sample_idx"], int)
                or row["sample_idx"] < 0):
            raise ValueError("sample_idx must be a non-negative integer")
        if type(row["greedy"]) is not bool or type(row["truncated"]) is not bool:
            raise ValueError("greedy and truncated must be bool")

        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        task_id = row["id"]
        if task_id in family_by_id and family_by_id[task_id] != row["family"]:
            raise ValueError("an id cannot belong to multiple families")
        family_by_id[task_id] = row["family"]
        key = (task_id, row["sample_idx"])
        if key in selected:
            raise ValueError("duplicate id and sample_idx")
        selected[key] = (
            row["family"],
            weak_verifier(row["text"], row["answer"])
            - verify_final_line(row["text"], row["answer"], row["truncated"]),
        )

    if not selected:
        return {}
    delta_by_id = {}
    for (task_id, _sample_idx), (family, delta) in selected.items():
        delta_by_id.setdefault(task_id, {"family": family, "deltas": []})["deltas"].append(delta)
    family_deltas = {}
    for entry in delta_by_id.values():
        family = entry["family"]
        family_deltas.setdefault(family, []).append(
            sum(entry["deltas"]) / len(entry["deltas"])
        )
    return {
        family: sum(values) / len(values)
        for family, values in sorted(family_deltas.items())
    }
