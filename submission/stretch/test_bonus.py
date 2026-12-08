import pytest

from submission.stretch.dr_grpo import dr_grpo_aggregate_loss
from submission.stretch.json_verifier import verify_net_quantity_json


def test_json_verifier_accepts_correct_integer():
    assert verify_net_quantity_json('{"net_quantity": 44}', "44") == 1.0
    assert verify_net_quantity_json('{"net_quantity": -7, "unit": "items"}', "-7") == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 44, "net_quantity": 44}', "44"),
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
    ('{"net_quantity": 44.0}', "44"),
    ('{"net_quantity": "44"}', "44"),
    ('{"net_quantity": 45}', "44"),
    ('{"other": 44}', "44"),
])
def test_json_verifier_rejects_invalid_values(text, answer):
    assert verify_net_quantity_json(text, answer) == 0.0


def test_dr_grpo_fixed_denominator_hand_calculation():
    # Kept losses sum to (-1 - 2) + (1 + 1 + 1 + 1) = 1.
    # Batch size 2 times fixed completion length 4 gives 1 / 8.
    assert dr_grpo_aggregate_loss(
        [[-1.0, -2.0], [1.0, 1.0, 1.0, 1.0]],
        [[1, 1], [1, 1, 1, 1]],
        max_completion_length=4,
    ) == pytest.approx(0.125)


def test_dr_grpo_masks_padding_and_rejects_invalid_lengths():
    assert dr_grpo_aggregate_loss([[2.0, 99.0]], [[1, 0]], 4) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[1]], True)
