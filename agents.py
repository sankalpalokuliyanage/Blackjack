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


class QLearningAgent(TabularAgent):
    """One-step updates with gamma = 1 for short, finite hands."""

    def __init__(self, epsilon=0.1, seed=None, alpha=0.05):
        super().__init__(epsilon, seed)
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha

    def future(self, state, action):
        return max(self.q[state])

    def update(self, state, action, reward, next_state, done, next_action=None):
        # A bust can exceed 21 and has no Q-table row.
        target = reward if done else reward + self.future(next_state, next_action)
        self.q[state][action] += self.alpha * (target - self.q[state][action])


class SARSAAgent(QLearningAgent):
    """Use the action selected by the current policy, including exploration."""

    def future(self, state, action):
        if action is None:
            raise ValueError("SARSA needs the selected next action.")
        return self.q[state][action]
