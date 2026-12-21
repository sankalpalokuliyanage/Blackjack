# 🃏 Blackjack | Learning from a complete hand

**One player holds Ace + 6. Another holds 10 + 7. Both see a dealer 6. Should a learning agent treat those hands as the same situation?**

This Python project compares a random player, first-visit Monte Carlo control, Q-learning and SARSA in a simplified card game. There are no bets or money. You can inspect every estimate and replay a deal with each player.

![Win, draw and loss percentages and mean reward for each player](results/comparison.svg)

## Play a hand

Use Python 3.10 or newer. All code uses the standard library. The graphical table requires Tkinter, which you can check with `python -m tkinter`.

```sh
git clone https://github.com/sankalpalokuliyanage/Blackjack.git
cd Blackjack
python simulator.py
```

The simulator opens with [saved estimates](results/values.csv), so you can start immediately.

1. Choose **Manual**. **Hit** draws a card. **Stick** hands control to the dealer.
2. Switch to **Monte Carlo**. Switching players resets the deal. Compare the two estimated rewards, then click **Agent step**.
3. Try **Q-Learning**, **SARSA** and **Random** on the same deal. **Play / Pause** advances automatically.
4. **Replay** restores the original deal and card sequence. A random player's actions can still change. **New hand** creates a different deal.

For a terminal game run `python environment.py` and use H, S, R and Q. Run `python random_demo.py` to watch a seeded random hand.

## Why the ace matters

An ace counts as 11 whenever that keeps the hand at or below 21. Otherwise it counts as 1. Draw an 8 on Ace + 6 and the total becomes 15. Draw the same card on 10 + 7 and the total becomes 25, a bust.

The agent observes **(player total, dealer upcard, usable ace)**. Here are two rows from the saved Monte Carlo table, rounded to three decimals.

| State | Stick estimate | Hit estimate | Higher estimate |
| --- | ---: | ---: | --- |
| (17, 6, True) | −0.097 | +0.140 | Hit |
| (17, 6, False) | +0.006 | −0.548 | Stick |

The estimates come from sampled hands. They can change with the seed, especially in rare states.

### Rules of this environment

- Cards are drawn independently with replacement. Tens and face cards together have probability 4/13. The dealer's visible ace is encoded as 1.
- The environment draws automatically while the initial player total is below 12. This leaves 10 totals × 10 upcards × 2 ace flags = **200 decision states** and **400 action values**.
- Stick is action 0 and Hit is action 1. A safe hit returns 0. A bust ends the hand immediately for −1. Even at 21 the player has a decision.
- After Stick, the dealer draws below 17 and stands on every 17 or higher, including a soft 17. A win gives +1, a loss −1 and a draw 0. A two-card 21 earns no special bonus.
- The observation never includes the hidden card. The display reveals it after the hand ends. A terminal bust observation can exceed 21, so check `done` before looking up another action.

## Three ways to learn

Imagine hitting on 12, reaching 17, then sticking and winning. The rewards are 0 and +1. We use a discount factor of 1, so the return from both decisions is +1.

**Monte Carlo** waits until the end. For each state and action it saw, it uses the return from their first occurrence. If the old mean was −0.2 after four visits, the fifth sample moves it to −0.2 + (1 − (−0.2)) / 5 = **0.04**.

**Q-learning** updates after each action. On the move from 12 to 17 it uses the larger of the two estimates at 17. **SARSA** uses the estimate for the action actually selected at 17. At the end both use the final reward alone.

See [agents.py](agents.py) for the update rules and [training.py](training.py) for how the next action is sampled once and then played.

## Read the maps

Each column is the dealer's visible card. Each row is the player's total. Compare the two halves to see what changes with a usable ace.

- **Top** shows the greedy policy. Mint H means Hit and gold S means Stick.
- **Bottom** shows the larger learned action value in each state. Coral indicates negative estimates and mint indicates positive ones. These are estimates of reward, not win probabilities.

![Monte Carlo decision and state-value heatmaps](results/monte-carlo.svg)

Compare the [Q-learning maps](results/q-learning.svg) and [SARSA maps](results/sarsa.svg).

## What happened in the test?

Each learner trained on 100,000 hands. We then disabled exploration and updates and tested all four players on the same 20,000 initial deals.

| Agent | Wins | Draws | Losses | Win rate | Mean reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 5,512 | 998 | 13,490 | 27.560% | −0.39890 |
| Monte Carlo | 8,377 | 1,757 | 9,866 | 41.885% | −0.07445 |
| Q-Learning | 8,419 | 1,838 | 9,743 | 42.095% | −0.06620 |
| SARSA | 8,299 | 1,908 | 9,793 | 41.495% | −0.07470 |

All three learners lost less often than Random. All still lost more hands than they won. Mean reward equals (wins − losses) / hands. Q-learning recorded 42 more wins than Monte Carlo in this run. One training seed is insufficient to establish a consistent ranking.

## Reproduce the experiment

Run these commands in order. The first two regenerate the tracked CSV and SVG reports.

```sh
python main.py
python visualization.py
python -m unittest -v
```

| Setting | Value |
| --- | --- |
| Training environment seed / policy seed | 42 / 7 |
| Training exploration | Fixed epsilon 0.1, random ties |
| TD learning rate | 0.05 |
| Monte Carlo learning rate | 1 / visit count |
| Evaluation seeds | 1,000,000 through 1,019,999 |
| Evaluation policy | Greedy with ties going to Stick. Random stays uniform. |

Each evaluation hand starts with its own seed. A longer hand cannot shift the next player's test deal. Training uses a continuous stream, so different choices can lead to different later hands.

Explore the [5,000-hand training blocks](results/training.csv), [evaluation counts](results/evaluation.csv) and [Q-table snapshots](results/values.csv). The snapshots are for playback. Training starts fresh and Monte Carlo visit counts are not persisted.
