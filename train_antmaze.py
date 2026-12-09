"""Train one method and seed using the shared AntMaze Giant protocol."""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

from run_antmaze import CHECKPOINTS, ENV_NAME, METHODS, ROOT

DISCOUNT = 0.995


def make_config(method, steps, batch_size, smoke):
    if method == 'pac':
        from agents.pac_fql_learner import get_config
        from pac_goal import GoalPACAgent

        config = get_config()
        # Goal relabeling uses rewards in {-1, 0}, so the support covers every discounted return.
        min_return = -1.0 / (1.0 - DISCOUNT)
        config.update(dict(
            train_steps=steps,
            hidden_dim=320,
            num_latents=32,
            alpha=300.0,
            v_min=min_return,
            v_max=0.0,
            num_atoms=round(-min_return) + 1,
        ))
        config.dataset = dict(value_p_curgoal=0.2, value_p_trajgoal=0.5, value_p_randomgoal=0.3)
        if smoke:
            config.update(dict(hidden_dim=32, num_heads=2, num_latents=4, actor_hidden_dims=(32, 32), warmup_steps=0))
        agent_class = GoalPACAgent
    else:
        # TRL and TQL use different top-level agents and utils packages.
        # Each worker imports only the packages for its method.
        sys.path.insert(0, str(ROOT / 'third_party' / 'trl'))
        from agents.trl import TRLAgent, get_config

        config = get_config()
        config.update(dict(
            actor_hidden_dims=(512, 512, 512),
            value_hidden_dims=(512, 512, 512),
            pe_type='rpg',
            oracle_distill=False,
        ))
        config.rpg.alpha = 0.7
        if smoke:
            config.update(dict(actor_hidden_dims=(32, 32), value_hidden_dims=(32, 32)))
        agent_class = TRLAgent

    config.discount = DISCOUNT
    config.dataset.update(dict(actor_p_trajgoal=1.0, actor_p_randomgoal=0.0, actor_geom_sample=False))
    if smoke:
        config.batch_size = 8
    elif batch_size is not None:
        config.batch_size = batch_size
    return agent_class, config


def reset_goal_episode(env, task_id, seed):
    import numpy as np

    # OGBench draws reset noise from NumPy and goal poses from random actions.
    training_rng = np.random.get_state()
    try:
        np.random.seed(seed)
        env.action_space.seed(seed)
        return env.reset(seed=seed, options={'task_id': task_id})
    finally:
        np.random.set_state(training_rng)


def evaluate(agent, env, method, seed, episodes, smoke):
    import jax
    import numpy as np

    if method == 'pac':
        from pac_goal import with_goal

    task_infos = env.unwrapped.task_infos
    if len(task_infos) != 5:
        raise RuntimeError(f'Expected five OGBench evaluation goals, got {len(task_infos)}.')
    results = {}
    for task_id, task in enumerate(task_infos, start=1):
        successes = 0
        for episode in range(episodes):
            episode_seed = int(np.random.SeedSequence([seed, task_id, episode]).generate_state(1)[0])
            rng = jax.random.PRNGKey(episode_seed)
            obs, info = reset_goal_episode(env, task_id, episode_seed)
            goal = info['goal']
            success = False
            done = False
            length = 0
            while not done:
                rng, key = jax.random.split(rng)
                if method == 'pac':
                    action = agent.sample_actions(with_goal(obs, goal), seed=key)
                else:
                    action = agent.sample_actions(obs, goals=goal, seed=key, temperature=0.0)
                obs, _, terminated, truncated, info = env.step(np.asarray(action).clip(-1, 1))
                success |= bool(info['success'])
                length += 1
                done = terminated or truncated or (smoke and length >= 3)
            successes += success
        results[f'task{task_id}:{task["task_name"]}'] = successes / episodes
    results['overall'] = float(np.mean(list(results.values())))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset-path', type=Path)
    parser.add_argument('--eval-episodes', type=int, default=15)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    import jax
    import numpy as np
    import ogbench
    from flax import serialization
    from tqdm import trange
    from third_party.trl.utils.datasets import Dataset, GCDataset

    steps = (1, 2, 3) if args.smoke else CHECKPOINTS
    episodes = 1 if args.smoke else args.eval_episodes
    agent_class, config = make_config(args.method, steps[-1], args.batch_size, args.smoke)
    np.random.seed(args.seed)
    env, train_fields, val_fields = ogbench.make_env_and_datasets(
        ENV_NAME, dataset_path=str(args.dataset_path) if args.dataset_path else None, compact_dataset=True,
    )
    del val_fields
    try:
        train_fields['actions'] = train_fields['actions'].clip(-1 + 1e-5, 1 - 1e-5)
        dataset = GCDataset(Dataset.create(**train_fields), config)
        agent = agent_class.create(args.seed, dataset.sample(1), config)
        args.output.mkdir(parents=True, exist_ok=False)
        metadata = dict(
            method=args.method, seed=args.seed, environment=ENV_NAME, mode='smoke' if args.smoke else 'benchmark',
            checkpoints=steps, episodes_per_goal=episodes, dataset_path=str(args.dataset_path) if args.dataset_path else None,
            dataset_rows=dataset.size, jax_backend=jax.default_backend(), config=config.to_dict(),
        )
        (args.output / 'config.json').write_text(json.dumps(metadata, indent=2) + '\n')
        started = time.monotonic()
        with (args.output / 'eval.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['step', 'goal', 'success_rate', 'episodes'])
            for step in trange(1, steps[-1] + 1, desc=f'{args.method} seed {args.seed}'):
                batch = dataset.sample(config.batch_size)
                agent, metrics = agent.update(batch)
                if step not in steps:
                    continue
                if not all(np.isfinite(np.asarray(value)).all() for value in metrics.values()):
                    raise FloatingPointError(f'Nonfinite training metrics at step {step}.')
                scores = evaluate(agent, env, args.method, args.seed, episodes, args.smoke)
                checkpoint = args.output / f'checkpoint-{step}.msgpack'
                temporary = checkpoint.with_suffix('.tmp')
                temporary.write_bytes(serialization.to_bytes(agent))
                temporary.replace(checkpoint)
                for goal, value in scores.items():
                    writer.writerow([step, goal, value, episodes * (len(scores) - 1 if goal == 'overall' else 1)])
                stream.flush()
                print(f'{args.method} step={step:,} success={scores["overall"]:.1%} elapsed={time.monotonic() - started:.1f}s')
    finally:
        env.close()


if __name__ == '__main__':
    main()
