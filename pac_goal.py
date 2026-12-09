"""Condition the upstream PAC-FQL critic and actors on an OGBench goal."""

import jax.numpy as jnp

from agents.pac_fql_learner import PACFQLActorAgent


def with_goal(observations, goals):
    observations = jnp.asarray(observations)
    goals = jnp.asarray(goals, dtype=observations.dtype)
    return jnp.concatenate((observations, goals), axis=-1)


def condition_batch(batch, goal_key, *, bootstrap=False):
    goal = batch[goal_key]
    conditioned = dict(batch, observations=with_goal(batch['observations'], goal))
    if bootstrap:
        conditioned['next_observations'] = with_goal(batch['next_observations'], goal)
    return conditioned


class GoalPACAgent(PACFQLActorAgent):
    @classmethod
    def create(cls, seed, example_batch, config):
        return super().create(seed, condition_batch(example_batch, 'value_goals'), config)

    def critic_loss(self, batch, grad_params, rng, step=None):
        conditioned = condition_batch(batch, 'value_goals', bootstrap=True)
        return super().critic_loss(conditioned, grad_params, rng, step=step)

    def actor_loss(self, batch, grad_params, rng):
        conditioned = condition_batch(batch, 'actor_goals')
        return super().actor_loss(conditioned, grad_params, rng)
