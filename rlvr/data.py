"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict, deque
import json
import re
from statistics import mean

from .prompting import prompt_hash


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
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là chuỗi.")
    tokens = iter(re.finditer(r"[0-9]+|\S", expr))
    current = next(tokens, None)

    def peek():
        return current.group() if current is not None else ""

    def consume():
        nonlocal current
        token = current
        current = next(tokens, None)
        return token

    def atom():
        if peek() == "(":
            consume()
            result = binary(atom_product, {"+", "-"})
            if peek() != ")":
                raise ValueError("Thiếu dấu ngoặc đóng.")
            consume()
            return result

        minus = consume() if peek() == "-" else None
        if not re.fullmatch(r"[0-9]+", peek()) or (minus and minus.end() != current.start()):
            raise ValueError("Cần một số nguyên ASCII hoặc biểu thức trong ngoặc.")
        digits = consume().group().lstrip("0") or "0"
        return f"-{digits}" if minus and digits != "0" else digits

    def binary(operand, operators):
        left = operand()
        while peek() in operators:
            operator = consume().group()
            right = operand()
            if operator in {"+", "*"} and right < left:
                left, right = right, left
            left = f"({left}{operator}{right})"
        return left

    def atom_product():
        return binary(atom, {"*"})

    result = binary(atom_product, {"+", "-"})
    if current is not None:
        raise ValueError("Token không hợp lệ sau biểu thức.")
    return result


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
    if not isinstance(rows, list):
        raise ValueError("Cần danh sách bài toán.")

    splits = {"train_pool": [], "dev": [], "heldout": []}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    candidates = []
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key] for key in ("id", "family", "expr", "split")
        ):
            raise ValueError("Bài toán thiếu id, family, expr hoặc split hợp lệ.")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or any(
            not isinstance(message, dict) or not all(isinstance(message.get(key), str) for key in ("role", "content"))
            for message in prompt
        ):
            raise ValueError("Prompt phải là danh sách message có role và content.")
        declared_split = row["split"]
        split = "heldout" if row["family"] in heldout_families else declared_split
        if declared_split not in splits or (split == "heldout" and row["family"] not in heldout_families):
            raise ValueError("Split không hợp lệ với họ bài.")
        try:
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
            digest = prompt_hash(prompt)
        except (TypeError, UnicodeError) as error:
            raise ValueError("Bài toán phải biểu diễn được dưới dạng JSON UTF-8.") from error
        order = row["id"], priority[split], canonical_row
        keys = {("id", row["id"]), ("prompt", digest), ("expr", expr_fingerprint(row["expr"]))}
        candidates.append((order, keys, split, row))

    seen = set()
    for _, keys, split, row in sorted(candidates, key=lambda candidate: candidate[0]):
        if seen.isdisjoint(keys):
            splits[split].append(row)
            seen.update(keys)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    _check_group_size(G)
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("p phải thuộc [0, 1].")
    return float(p**G + (1 - p)**G)


def _check_group_size(size):
    if type(size) is not int or size < 1:
        raise ValueError("G phải là số nguyên dương.")


def _validated_passrates(passrates):
    if not isinstance(passrates, list):
        raise ValueError("Cần danh sách passrate.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key] for key in ("id", "family")
        ):
            raise ValueError("Passrate thiếu id hoặc family hợp lệ.")
        count, samples = row.get("c"), row.get("n", 8)
        if type(count) is not int or not 0 <= count <= 8 or type(samples) is not int or samples != 8:
            raise ValueError("Passrate cần c nguyên trong [0, 8] trên 8 mẫu.")
        if row["id"] in by_id:
            raise ValueError(f"ID passrate bị lặp: {row['id']}")
        by_id[row["id"]] = row
    return by_id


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
    if (any(type(value) is not int for value in (n, lo, hi)) or n < 0
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Tham số lọc passrate không hợp lệ.")
    eligible = sorted(
        (row for row in _validated_passrates(passrates).values() if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Số bài đủ điều kiện ít hơn n.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family = defaultdict(deque)
    for row in eligible:
        by_family[row["family"]].append(row["id"])
    remaining = deque(by_family[family] for family in sorted(by_family))
    selected = []
    for _ in range(n):
        family_ids = remaining.popleft()
        selected.append(family_ids.popleft())
        if family_ids:
            remaining.append(family_ids)
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    _check_group_size(G)
    by_id = _validated_passrates(passrates)
    if not isinstance(ids, list) or any(not isinstance(task_id, str) or task_id not in by_id for task_id in ids):
        raise ValueError("ID dự đoán phải có trong passrate.")
    if len(ids) != len(set(ids)):
        raise ValueError("ID dự đoán không được lặp.")
    return mean(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) if ids else 0.0
