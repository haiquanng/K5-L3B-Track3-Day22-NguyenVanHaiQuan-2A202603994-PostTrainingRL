"""S4: gộp loss của Dr. GRPO với mẫu số theo độ dài cố định."""

from rlvr.objectives import aggregate_loss


def aggregate_dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Chia tổng loss của token hợp lệ cho số completion nhân với max_len."""
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len phải là số nguyên dương.")

    token_mean = aggregate_loss(per_token, mask, "dapo")
    lengths = [sum(row) for row in mask]
    if any(length > max_len for length in lengths):
        raise ValueError("Completion có nhiều token hợp lệ hơn max_len.")
    return token_mean * sum(lengths) / (len(lengths) * max_len) if lengths else 0.0
