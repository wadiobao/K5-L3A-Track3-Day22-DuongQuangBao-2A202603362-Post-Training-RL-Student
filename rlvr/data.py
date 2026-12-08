"""Split tasks and calibrate offline group sampling."""

import ast
import json
import math
import re

from rlvr.prompting import prompt_hash


def _canonical_integer(value: str) -> bool:
    return value == "0" or bool(re.fullmatch(r"-[1-9][0-9]*|[1-9][0-9]*", value))


def _canonical_expr_node(node: ast.AST) -> str:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError("expression contains a non-integer literal")
        return str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if not isinstance(node.operand, ast.Constant):
            raise ValueError("minus must apply to an integer literal")
        if isinstance(node.operand.value, bool) or not isinstance(node.operand.value, int):
            raise ValueError("minus must apply to an integer literal")
        value = -node.operand.value
        return str(value)
    if isinstance(node, ast.BinOp):
        left = _canonical_expr_node(node.left)
        right = _canonical_expr_node(node.right)
        if isinstance(node.op, ast.Add):
            op = "+"
        elif isinstance(node.op, ast.Sub):
            op = "-"
        elif isinstance(node.op, ast.Mult):
            op = "*"
        else:
            raise ValueError("unsupported expression operator")
        if op in ("+", "*"):
            left, right = sorted((left, right))
        return "(" + left + op + right + ")"
    raise ValueError("unsupported expression syntax")


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr must be a string")
    if not expr or not re.fullmatch(r"[0-9+\-*()\s]+", expr):
        raise ValueError("unsupported expression syntax")
    if re.search(r"[^\x00-\x7f]", expr):
        raise ValueError("expression must use ASCII characters")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError):
        raise ValueError("invalid expression") from None
    return _canonical_expr_node(tree.body)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(heldout_families, tuple):
        raise ValueError("heldout_families must be a tuple")
    if any(not isinstance(family, str) or not family for family in heldout_families):
        raise ValueError("heldout_families contains an invalid family")

    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    candidates = []
    heldout_set = set(heldout_families)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("invalid id")
        family = row.get("family")
        if not isinstance(family, str) or not family:
            raise ValueError("invalid family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not isinstance(expr, str):
            raise ValueError("invalid expr")
        if not isinstance(prompt, list):
            raise ValueError("invalid prompt")
        for message in prompt:
            if not isinstance(message, dict):
                raise ValueError("invalid prompt")
            if "role" in message and not isinstance(message["role"], str):
                raise ValueError("invalid prompt")
            if not isinstance(message.get("content"), str):
                raise ValueError("invalid prompt")
        if split not in ("train_pool", "dev", "heldout"):
            raise ValueError("invalid split")
        if family in heldout_set:
            effective_split = "heldout"
        else:
            if split not in ("train_pool", "dev"):
                raise ValueError("non-heldout family has invalid split")
            effective_split = split
        expr_fingerprint(expr)
        candidates.append((row, effective_split))

    candidates.sort(key=lambda item: (
        item[0]["id"],
        priority[item[1]],
        json.dumps(item[0], ensure_ascii=False, sort_keys=True),
    ))

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids = set()
    seen_prompts = set()
    seen_fingerprints = set()
    for row, effective_split in candidates:
        row_id = row["id"]
        prompt_hash_value = prompt_hash(row["prompt"])
        fingerprint = expr_fingerprint(row["expr"])
        if row_id in seen_ids or prompt_hash_value in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(prompt_hash_value)
        seen_fingerprints.add(fingerprint)
        result[effective_split].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p must be a finite number")
    if not math.isfinite(p) or p < 0 or p > 1:
        raise ValueError("p must be between 0 and 1")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be a positive integer")
    p = float(p)
    if p == 0.0 or p == 1.0 or G == 1:
        return 1.0
    return p ** G + (1.0 - p) ** G


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if isinstance(lo, bool) or not isinstance(lo, int) or not 0 <= lo <= 8:
        raise ValueError("lo is out of range")
    if isinstance(hi, bool) or not isinstance(hi, int) or not 0 <= hi <= 8:
        raise ValueError("hi is out of range")
    if lo > hi:
        raise ValueError("lo must not exceed hi")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be bool")
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")

    seen_ids = set()
    eligible = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("invalid passrate row")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("invalid id")
        if row_id in seen_ids:
            raise ValueError("duplicate id")
        seen_ids.add(row_id)
        if not isinstance(family, str) or not family:
            raise ValueError("invalid family")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("invalid c")
        if "n" in row:
            n_value = row["n"]
            if isinstance(n_value, bool) or not isinstance(n_value, int) or n_value != 8:
                raise ValueError("n must equal 8")
        if lo <= c <= hi:
            eligible.append(row)

    if len(eligible) < n:
        raise ValueError("not enough eligible ids")
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row)
    families = sorted(by_family)
    offsets = {family: 0 for family in families}
    selected = []
    while len(selected) < n:
        made_progress = False
        for family in families:
            offset = offsets[family]
            family_rows = by_family[family]
            if offset < len(family_rows):
                selected.append(family_rows[offset]["id"])
                offsets[family] += 1
                made_progress = True
                if len(selected) == n:
                    break
        if not made_progress:
            break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be a positive integer")
    if not isinstance(passrates, list) or not isinstance(ids, list):
        raise ValueError("passrates and ids must be lists")
    if any(not isinstance(row_id, str) or not row_id for row_id in ids):
        raise ValueError("invalid id")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate id in ids")

    passrate_by_id = {}
    seen_ids = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("invalid passrate row")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("invalid id")
        if row_id in seen_ids:
            raise ValueError("duplicate id")
        seen_ids.add(row_id)
        if not isinstance(family, str) or not family:
            raise ValueError("invalid family")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("invalid c")
        if "n" in row:
            n_value = row["n"]
            if isinstance(n_value, bool) or not isinstance(n_value, int) or n_value != 8:
                raise ValueError("n must equal 8")
        passrate_by_id[row_id] = c

    if any(row_id not in passrate_by_id for row_id in ids):
        raise ValueError("missing id")
    if not ids:
        return 0.0
    probabilities = [zero_std_prob(passrate_by_id[row_id] / 8.0, G) for row_id in ids]
    return sum(probabilities) / len(probabilities)
