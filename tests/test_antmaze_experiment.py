import tempfile
import unittest
from pathlib import Path

import numpy as np

from run_antmaze import CHECKPOINTS, ENV_NAME, read_scores, write_summary
from tql_goal import condition_batch


class AntMazeExperimentTest(unittest.TestCase):
    def test_tql_routes_actor_and_critic_goals_separately(self):
        batch = dict(
            observations=np.array([[1, 2]], dtype=np.float32),
            next_observations=np.array([[3, 4]], dtype=np.float32),
            value_goals=np.array([[5, 6]], dtype=np.float32),
            actor_goals=np.array([[7, 8]], dtype=np.float32),
            actions=np.array([[0.2]], dtype=np.float32),
            rewards=np.array([-1.0], dtype=np.float32),
            masks=np.array([1.0], dtype=np.float32),
        )
        value = condition_batch(batch, 'value_goals', bootstrap=True)
        actor = condition_batch(batch, 'actor_goals')
        np.testing.assert_array_equal(value['observations'], [[1, 2, 5, 6]])
        np.testing.assert_array_equal(value['next_observations'], [[3, 4, 5, 6]])
        np.testing.assert_array_equal(actor['observations'], [[1, 2, 7, 8]])
        np.testing.assert_array_equal(value['rewards'], batch['rewards'])
        np.testing.assert_array_equal(batch['observations'], [[1, 2]])

    def test_environment_and_checkpoints(self):
        self.assertEqual(ENV_NAME, 'antmaze-giant-navigate-v0')
        self.assertEqual(CHECKPOINTS, (100_000, 200_000, 400_000))

    def test_evaluation_reset_pairs_global_noise_without_advancing_training_rng(self):
        import gymnasium as gym
        import ogbench  # Registers the environments.

        from train_antmaze import reset_goal_episode

        env = gym.make('antmaze-giant-v0')
        try:
            for task_id in range(1, 6):
                np.random.seed(73)
                first_obs, first_info = reset_goal_episode(env, task_id=task_id, seed=9)
                observed_training_draw = np.random.random()
                np.random.seed(73)
                self.assertEqual(observed_training_draw, np.random.random())
                np.random.random(5)
                env.action_space.sample()
                second_obs, second_info = reset_goal_episode(env, task_id=task_id, seed=9)
                np.testing.assert_array_equal(first_obs, second_obs)
                np.testing.assert_array_equal(first_info['goal'], second_info['goal'])
        finally:
            env.close()

    def test_summary_pairs_the_same_seed_and_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            for method, seed, value in [('tql', 0, 0.4), ('tql', 1, 0.8), ('trl', 0, 0.1)]:
                path = output / method / f'seed-{seed}'
                path.mkdir(parents=True)
                (path / 'eval.csv').write_text(
                    f'step,goal,success_rate,episodes\n100000,overall,{value},5\n'
                )
            records = read_scores(output, ('tql', 'trl'), (0, 1), CHECKPOINTS)
            write_summary(output, records)
            lines = (output / 'paired_delta.csv').read_text().splitlines()
            self.assertEqual(len(lines), 2)
            step, goal, n, delta, error = lines[1].split(',')
            self.assertEqual((step, goal, n, error), ('100000', 'overall', '1', ''))
            self.assertAlmostEqual(float(delta), 30.0)


if __name__ == '__main__':
    unittest.main()
