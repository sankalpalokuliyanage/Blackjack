"""Textbook Blackjack with replacement. Run this file to play in a terminal."""
from numbers import Integral
from random import Random

State = tuple[int, int, bool]


def usable_ace(hand: list[int]) -> bool:
    """Aces start at 1. At most one can add 10 without going over 21."""
    return 1 in hand and sum(hand) + 10 <= 21


def hand_value(hand: list[int]) -> int:
    return sum(hand) + (10 if usable_ace(hand) else 0)


class BlackjackEnvironment:
    """Only the dealer's first card is part of the agent's observation."""

    STICK, HIT = range(2)
    # A, 2 through 10, J, Q, K. Each draw is independent.
    CARDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10)
    num_states = 10 * 10 * 2
    num_actions = 2

    def __init__(self, seed=None):
        self.rng = Random(seed)
        self.reset()

    def draw_card(self) -> int:
        return self.rng.choice(self.CARDS)

    @property
    def state(self) -> State:
        return hand_value(self.player), self.dealer[0], usable_ace(self.player)

    def reset(self, seed=None) -> State:
        """Deal a fresh hand. Below 12, drawing another card is always safe."""
        if seed is not None:
            self.rng.seed(seed)
        self.done = False
        self.player = [self.draw_card(), self.draw_card()]
        self.dealer = [self.draw_card(), self.draw_card()]
        while hand_value(self.player) < 12:
            self.player.append(self.draw_card())
        return self.state

    def step(self, action: int) -> tuple[State, int, bool]:
        """Return (observation, reward, done). A bust is a terminal observation."""
        if self.done:
            raise RuntimeError("Hand finished. Call reset() to play again.")
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("Action must be an integer.")
        if action not in (self.STICK, self.HIT):
            raise ValueError("Choose STICK (0) or HIT (1).")

        if action == self.HIT:
            self.player.append(self.draw_card())
            self.done = hand_value(self.player) > 21
            return self.state, -1 if self.done else 0, self.done

        # The dealer sticks on all 17s, including Ace + 6.
        while hand_value(self.dealer) < 17:
            self.dealer.append(self.draw_card())
        player = hand_value(self.player)
        dealer = hand_value(self.dealer)
        if dealer > 21 or player > dealer:
            reward = 1
        elif player < dealer:
            reward = -1
        else:
            reward = 0
        self.done = True
        return self.state, reward, self.done

    def render(self) -> str:
        def cards(hand):
            return " ".join("[A]" if card == 1 else f"[{card}]" for card in hand)

        if self.done:
            dealer = f"{cards(self.dealer)} = {hand_value(self.dealer)}"
        else:
            dealer = cards(self.dealer[:1]) + " [?]"
        ace = " (usable Ace)" if usable_ace(self.player) else ""
        return f"Dealer: {dealer}\nPlayer: {cards(self.player)} = {hand_value(self.player)}{ace}"


def play():
    env = BlackjackEnvironment()
    actions = {"h": env.HIT, "s": env.STICK}
    print("Blackjack | A = 1 or 11 | Dealer sticks on 17")
    print(env.render())
    while True:
        try:
            key = input("H hit, S stick, R new hand, Q quit: ").strip().lower()
        except EOFError:
            break
        if key == "q":
            break
        if key == "r":
            env.reset()
            print(env.render())
        elif env.done:
            print("Press R for a new hand.")
        elif key in actions:
            state, reward, done = env.step(actions[key])
            print(env.render())
            if done:
                print({1: "You win!", 0: "Draw.", -1: "You lose."}[reward], f"Reward {reward:+d}")
            else:
                print(f"State {state} | Reward 0")
        else:
            print("Unknown key.")


if __name__ == "__main__":
    play()
