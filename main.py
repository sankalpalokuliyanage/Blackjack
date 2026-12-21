"""Rebuild the comparison and saved estimates with Python's standard library."""
import csv
from pathlib import Path

from agents import MonteCarloAgent, QLearningAgent, SARSAAgent, RandomAgent
from training import evaluate, train

RESULTS = Path(__file__).resolve().parent / "results"
LEARNERS = {"Monte Carlo": MonteCarloAgent, "Q-Learning": QLearningAgent,
            "SARSA": SARSAAgent}


def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(name):
    with (RESULTS / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def load_agents():
    agents = {name: cls(seed=7) for name, cls in LEARNERS.items()}
    for row in read("values.csv"):
        s = int(row["total"]), int(row["dealer"]), bool(int(row["soft"]))
        agents[row["agent"]].q[s] = [float(row["stick"]), float(row["hit"])]
    return agents


def main():
    history, values, scores = [], [], []
    for name, cls in {"Random": RandomAgent, **LEARNERS}.items():
        agent = cls(seed=7)
        if name in LEARNERS:
            history.extend(dict(agent=name, **block) for block in train(agent))
            for (total, dealer, soft), (stick, hit) in agent.q.items():
                values.append(dict(agent=name, total=total, dealer=dealer,
                                   soft=int(soft), stick=stick, hit=hit))
        scores.append(dict(agent=name, **evaluate(agent)))
        print(scores[-1])
    save("training.csv", history)
    save("values.csv", values)
    save("evaluation.csv", scores)


if __name__ == "__main__":
    main()
