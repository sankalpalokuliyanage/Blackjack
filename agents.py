"""Policies only receive the player's observation."""
from random import Random

from environment import BlackjackEnvironment as Game, State


class RandomAgent:
    def __init__(self, seed=None):
        self.rng = Random(seed)

    def choose_action(self, state: State, *, explore=True) -> int:
        return self.rng.choice((Game.STICK, Game.HIT))
