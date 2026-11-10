"""CPU-only parity of onboard NumPy features with the shared torch contract."""

import numpy as np
import pytest

from deployment.common import contract
from deployment.robot import features


@pytest.mark.parametrize("schema,dimension", [("legacy99", 99), ("paper93", 93)])
def test_observation_and_history_match_training_contract(schema, dimension):
    generator = np.random.default_rng(2468)
    for _ in range(64):
        arguments = [generator.normal(size=width).astype(np.float32)
                     for width in (29, 29, 4, 3, 29, 4, 29)]
        reference = arguments[5] if schema == "legacy99" else None
        call = (*arguments[:5], reference, arguments[6])
        expected = contract.build_observation(*call, schema=schema)
        actual = features.build_observation(*call, schema=schema)
        assert actual.shape == (dimension,) and actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
        history = features.initialize_history(actual, 10, schema=schema)
        np.testing.assert_array_equal(
            history, contract.initialize_history(actual, 10, schema=schema))
        next_observation = generator.normal(size=dimension).astype(np.float32)
        original = history.copy()
        np.testing.assert_array_equal(
            features.update_history(history, next_observation, schema=schema),
            contract.update_history(history, next_observation, schema=schema))
        np.testing.assert_array_equal(history, original)


@pytest.mark.parametrize("row_count,goal_frames", [(1, 10), (2, 10), (11, 10), (30, 10), (128, 4)])
def test_current_goal_matches_training_contract_including_tail_velocities(row_count, goal_frames):
    generator = np.random.default_rng(1357 + row_count)
    for _ in range(16):
        reference = generator.normal(size=(row_count, 71)).astype(np.float32)
        expected = contract.build_goals(reference, goal_frames, hold_final_velocity=True)[0]
        actual = features.build_current_goal(reference, goal_frames)
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)


def test_degenerate_headings_match_the_shared_yaw_definition():
    reference = np.zeros((11, 71), dtype=np.float32)
    reference[:, 3:7] = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
    actual = features.build_current_goal(reference, 10)
    expected = contract.build_goals(reference, 10, hold_final_velocity=True)[0]
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("invalid", [np.zeros((11, 71)), np.full((11, 71), np.nan), np.zeros((2, 70))])
def test_invalid_goals_are_rejected(invalid):
    with pytest.raises(ValueError):
        features.build_current_goal(invalid, 10)
