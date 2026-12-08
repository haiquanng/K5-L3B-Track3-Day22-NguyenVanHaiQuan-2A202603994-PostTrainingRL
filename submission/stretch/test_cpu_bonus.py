import pytest

from submission.stretch.dr_grpo import aggregate_dr_grpo_loss
from submission.stretch.json_verifier import verify_json


@pytest.mark.parametrize("text", [
    '{"net_quantity": 2, "net_quantity": 1}',
    '{"net_quantity": true}',
    '{"net_quantity": 2}',
    '{"net_quantity": 1.0}',
    '[{"net_quantity": 1}]',
    '{"net_quantity": 1, "note": NaN}',
])
def test_json_verifier_rejects_invalid_completion(text):
    assert verify_json(text, "1") == 0.0


def test_json_verifier_accepts_correct_signed_integer():
    assert verify_json('{"net_quantity": -3}', "-3") == 1.0


def test_dr_grpo_uses_fixed_length_denominator():
    losses = [[-1, 100], [1, 1, 1]]
    mask = [[1, 0], [1, 1, 1]]
    assert aggregate_dr_grpo_loss(losses, mask, max_len=4) == 0.25


def test_dr_grpo_empty_and_fully_masked_batches():
    assert aggregate_dr_grpo_loss([], [], max_len=4) == 0.0
    assert aggregate_dr_grpo_loss([[3.0]], [[0]], max_len=4) == 0.0


def test_dr_grpo_rejects_completions_with_too_many_active_tokens():
    with pytest.raises(ValueError):
        aggregate_dr_grpo_loss([[1.0, 1.0]], [[1, 1]], max_len=1)
