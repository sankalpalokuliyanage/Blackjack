"""Policies only receive the player's observation."""
from random import Random

from environment import BlackjackEnvironment as Game, State


class RandomAgent:
    def __init__(self, seed=None):
        self.rng = Random(seed)

    def choose_action(self, state: State, *, explore=True) -> int:
        return self.rng.choice((Game.STICK, Game.HIT))


class TabularAgent:
    def __init__(self, epsilon=0.1, seed=None):
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        self.epsilon = epsilon
        self.rng = Random(seed)
        self.q = {(total, dealer, soft): [0.0, 0.0]
                  for total in range(12, 22)
                  for dealer in range(1, 11)
                  for soft in (False, True)}

    def choose_action(self, state: State, *, explore=True) -> int:
        stick, hit = self.q[state]
        if explore and (self.rng.random() < self.epsilon or stick == hit):
            return self.rng.randrange(2)
        return Game.HIT if hit > stick else Game.STICK


class MonteCarloAgent(TabularAgent):
    """First-visit control with undiscounted returns."""

    def __init__(self, epsilon=0.1, seed=None):
        super().__init__(epsilon, seed)
        self.counts = {state: [0, 0] for state in self.q}

    def learn_episode(self, episode):
        # Each record contains the observation, action and subsequent reward.
        remaining = sum(reward for _, _, reward in episode)
        visited = set()
        for state, action, reward in episode:
            if (state, action) not in visited:
                visited.add((state, action))
                self.counts[state][action] += 1
                n = self.counts[state][action]
                self.q[state][action] += (remaining - self.q[state][action]) / n
            remaining -= reward
