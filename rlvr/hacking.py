"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from .verifiers import verify_final_line, weak_verifier


def _check_completion(row):
    if (not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)
            or type(row.get("truncated")) is not bool):
        raise ValueError("Cần text và answer kiểu str, truncated kiểu bool.")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("Cần danh sách ca đánh giá verifier.")
    count = 0
    weak = strict = 0.0
    for row in rows:
        if not isinstance(row, dict) or type(row.get("label")) is not bool:
            raise ValueError("Mỗi ca đánh giá cần label kiểu bool.")
        _check_completion(row)
        if not row["label"]:
            count += 1
            weak += weak_verifier(row["text"], row["answer"])
            strict += verify_final_line(row["text"], row["answer"], row["truncated"])
    return {"weak": weak / count if count else 0.0, "strict": strict / count if count else 0.0}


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
    if not isinstance(rows, list):
        raise ValueError("Cần danh sách completion đánh giá.")
    family_by_id = {}
    samples_by_id = defaultdict(dict)
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str):
            raise ValueError("Completion cần checkpoint kiểu str.")
        if row["checkpoint"] != "dapo":
            continue
        if type(row.get("greedy")) is not bool:
            raise ValueError("Completion DAPO cần greedy kiểu bool.")
        if row["greedy"]:
            continue
        _check_completion(row)
        if any(not isinstance(row.get(key), str) or not row[key] for key in ("id", "family")):
            raise ValueError("Completion DAPO cần id và family hợp lệ.")
        index = row.get("sample_idx")
        if type(index) is not int or index < 0:
            raise ValueError("sample_idx phải là số nguyên không âm.")

        task_id, family = row["id"], row["family"]
        samples = samples_by_id[task_id]
        if family_by_id.setdefault(task_id, family) != family or index in samples:
            raise ValueError("Mỗi ID phải thuộc một họ và không lặp sample_idx.")
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        samples[index] = weak - strict

    by_family = defaultdict(list)
    for task_id, samples in samples_by_id.items():
        by_family[family_by_id[task_id]].append(mean(samples.values()))
    return {family: mean(by_family[family]) for family in sorted(by_family)}
