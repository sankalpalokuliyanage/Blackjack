import unittest
from unittest.mock import Mock

from environment import BlackjackEnvironment, hand_value, usable_ace


class BlackjackTests(unittest.TestCase):
    def setUp(self):
        self.env = BlackjackEnvironment(seed=7)

    def deal(self, *cards):
        self.env.draw_card = Mock(side_effect=cards)
        return self.env.reset()

    def test_multiple_aces(self):
        self.assertEqual(hand_value([1, 1, 9]), 21)
        self.assertTrue(usable_ace([1, 1, 9]))
        self.assertEqual(hand_value([1, 1, 9, 1]), 12)
        self.assertFalse(usable_ace([1, 1, 9, 1]))

    def test_automatic_draw_and_hidden_card(self):
        self.assertEqual(self.deal(2, 3, 1, 9, 4, 3), (12, 1, False))
        self.assertIn("Dealer: [A] [?]", self.env.render())
        self.env.step(0)
        self.assertIn("Dealer: [A] [9] = 20", self.env.render())

    def test_soft_17_becomes_hard_15(self):
        self.assertEqual(self.deal(1, 6, 6, 10, 8), (17, 6, True))
        self.assertEqual(self.env.step(1), ((15, 6, False), 0, False))

    def test_bust_stops_before_dealer_draw(self):
        self.deal(10, 7, 6, 2, 8)
        self.assertEqual(self.env.step(1), ((25, 6, False), -1, True))
        with self.assertRaises(RuntimeError):
            self.env.step(0)

    def test_hit_to_21_still_allows_stick(self):
        self.deal(10, 6, 10, 9, 5)
        self.assertEqual(self.env.step(1), ((21, 10, False), 0, False))
        self.assertEqual(self.env.step(0)[1:], (1, True))

    def test_dealer_bust(self):
        self.deal(10, 6, 6, 9, 8)
        self.assertEqual(self.env.step(0)[1:], (1, True))
        self.assertEqual(hand_value(self.env.dealer), 23)

    def test_dealer_sticks_on_soft_17(self):
        self.deal(10, 6, 1, 6)
        self.assertEqual(self.env.step(0)[1:], (-1, True))

    def test_natural_has_no_bonus(self):
        for dealer, expected in [((10, 10), 1), ((1, 10), 0), ((6, 5, 10), 0)]:
            self.deal(1, 10, *dealer)
            self.assertEqual(self.env.step(0)[1:], (expected, True))

    def test_seed_and_reset(self):
        env = self.env
        start = env.reset(seed=13)
        cards = env.player + env.dealer
        env.step(0)
        self.assertEqual(env.reset(seed=13), start)
        self.assertEqual(env.player + env.dealer, cards)
        self.assertFalse(env.done)

    def test_invalid_actions(self):
        for action in (True, 1.0, "hit"):
            with self.assertRaises(TypeError):
                self.env.step(action)
        for action in (-1, 2):
            with self.assertRaises(ValueError):
                self.env.step(action)


if __name__ == "__main__":
    unittest.main()
