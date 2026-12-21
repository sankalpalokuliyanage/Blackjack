import unittest
from copy import deepcopy

from agents import MonteCarloAgent, QLearningAgent, SARSAAgent, RandomAgent
from training import evaluate, train


class TrainingTests(unittest.TestCase):
    def test_training_and_frozen_evaluation(self):
        for cls in (MonteCarloAgent, QLearningAgent, SARSAAgent):
            agent = cls(seed=7)
            history = train(agent, 501, block=250)
            self.assertEqual([b["hands"] for b in history], [250, 250, 1])
            self.assertTrue(any(any(row) for row in agent.q.values()))
            before = deepcopy(agent.q)
            result = evaluate(agent, 200)
            self.assertEqual(before, agent.q)
            self.assertEqual(result, evaluate(agent, 200))
            self.assertEqual(result["wins"]+result["draws"]+result["losses"], 200)

    def test_random_repeatability(self):
        self.assertEqual(evaluate(RandomAgent(2), 300), evaluate(RandomAgent(2), 300))

    def test_invalid_sizes(self):
        with self.assertRaises(ValueError):
            train(MonteCarloAgent(), 0)
        with self.assertRaises(ValueError):
            evaluate(RandomAgent(), -1)
