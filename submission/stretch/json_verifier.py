"""S3: verifier cho số lượng tồn ròng trong JSON."""

import json

from rlvr.verifiers import verify_integer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Khóa JSON bị lặp: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Giá trị không thuộc chuẩn JSON: {value}")


def verify_json(text: str, answer: str) -> float:
    """Trả 1.0 nếu JSON hợp lệ chứa ``net_quantity`` nguyên khớp đáp án."""
    if not isinstance(text, str):
        return 0.0
    try:
        value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(value, dict) or type(value.get("net_quantity")) is not int:
        return 0.0
    return verify_integer(str(value["net_quantity"]), answer)
