"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from math import ceil, comb, fsum
from random import Random
from statistics import mean

from .objectives import _finite_number


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần các số nguyên thỏa 1 ≤ k ≤ n và 0 ≤ c ≤ n.")
    return (comb(n, k) - comb(n - c, k)) / comb(n, k)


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
    if type(iters) is not int or iters <= 0 or type(seed) is not int:
        raise ValueError("Bootstrap cần số vòng nguyên dương và seed nguyên.")
    if (not all(isinstance(values, dict) for values in (a, b, families)) or not a
            or a.keys() != b.keys() or a.keys() != families.keys()):
        raise ValueError("Hai tập điểm và họ bài phải có cùng tập ID khác rỗng.")
    if (any(not isinstance(task_id, str) or not task_id for task_id in a)
            or any(not isinstance(family, str) or not family for family in families.values())
            or not all(map(_finite_number, a.values())) or not all(map(_finite_number, b.values()))):
        raise ValueError("Bootstrap cần ID, họ bài và điểm hữu hạn hợp lệ.")

    by_family = defaultdict(list)
    for task_id in sorted(a):
        by_family[families[task_id]].append(a[task_id] - b[task_id])
    groups = [(by_family[family], len(by_family[family])) for family in sorted(by_family)]
    count = len(a)
    estimate = fsum(delta for values, _ in groups for delta in values) / count

    rng = Random(seed)
    draws = sorted(
        fsum(values[rng.randrange(size)] for values, size in groups for _ in range(size)) / count
        for _ in range(iters)
    )
    return estimate, draws[ceil(0.025 * iters) - 1], draws[ceil(0.975 * iters) - 1]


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
    if (not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes, bytearray))
            or any(type(k) is not int or k < 1 for k in k_list) or len(k_list) != len(set(k_list))):
        raise ValueError("k_list cần dãy số nguyên dương không lặp.")
    if not isinstance(rows, list):
        raise ValueError("Cần danh sách completion đã chấm.")

    checkpoints = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        _check_scored_row(row)
        samples = checkpoints[row["checkpoint"]][row["id"]]
        index = row["sample_idx"]
        if index in samples or (samples and next(iter(samples.values()))["family"] != row["family"]):
            raise ValueError("Một checkpoint và ID phải có duy nhất một họ và không lặp sample_idx.")
        samples[index] = row

    summaries = {}
    for name, grouped in sorted(checkpoints.items()):
        overall = []
        families = defaultdict(list)
        for samples in grouped.values():
            completions = list(samples.values())
            sampled = [row["correct"] for row in completions if not row["greedy"]]
            greedy = [row["correct"] for row in completions if row["greedy"]]
            if not sampled or len(greedy) != 1 or max(k_list, default=0) > len(sampled):
                raise ValueError("Mỗi ID cần đúng một mẫu greedy và đủ mẫu thường cho pass@k.")
            task = (len(sampled), sum(sampled), greedy[0], completions)
            overall.append(task)
            families[completions[0]["family"]].append(task)
        summaries[name] = _summarize_groups(overall, k_list)
        summaries[name]["by_family"] = {
            family: _summarize_groups(groups, k_list) for family, groups in sorted(families.items())
        }
    return summaries


def _check_scored_row(row):
    if not isinstance(row, dict) or any(
        not isinstance(row.get(key), str) or not row[key] for key in ("checkpoint", "family", "id")
    ):
        raise ValueError("Completion cần checkpoint, family và id hợp lệ.")
    if any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated")):
        raise ValueError("greedy, formatted và truncated phải là bool.")
    if (any(type(row.get(key)) is not int or row[key] < 0 for key in ("sample_idx", "length"))
            or type(row.get("correct")) is not int or row["correct"] not in (0, 1)):
        raise ValueError("Completion cần sample_idx và length nguyên không âm, correct bằng 0 hoặc 1.")


def _summarize_groups(groups, ks):
    rows = [row for _, _, _, completions in groups for row in completions]
    result = {
        f"pass_at_{k}": mean(pass_at_k(n, c, k) for n, c, _, _ in groups) for k in ks
    }
    result.update(
        greedy_accuracy=sum(greedy for _, _, greedy, _ in groups) / len(groups),
        format_rate=sum(row["formatted"] for row in rows) / len(rows),
        truncation_rate=sum(row["truncated"] for row in rows) / len(rows),
        mean_length=sum(row["length"] for row in rows) / len(rows),
    )
    return result
