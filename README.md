# TicTac AI — Game Intelligence Lab

An interactive AI engineering project that turns Tic-Tac-Toe into a testbed for adversarial search, state-space optimization, stochastic planning, and reinforcement learning.

All engines run locally in Python. No API keys, external model services, or paid APIs are needed.

## Workspaces

- **Play:** Human vs AI, AI vs AI with independent engines, local two-player mode, adjustable playback, optimal hints, undo/redo, session scores, replay and CSV exports.
- **Position lab:** legal setup from move sequences, tactical presets, adjustable lookahead and move ordering, candidate board inspection, principal variations, bounded search-event trace, and matched full-depth benchmarks.
- **Arena:** reproducible agent tournaments with seeded paired openings, alternating sides, per-game results, timing and CSV export.
- **Learning lab:** train a tabular Q-learning agent, adjust learning parameters, chart learning outcomes, evaluate frozen policies and export learned state-action values.
- **Guide:** explanations of algorithms and metric interpretation.

## AI engines

| Engine | Method |
|---|---|
| Minimax | Adversarial search with a depth-limited heuristic or full terminal search |
| Alpha-beta pruning | Exact bound-based pruning |
| Memoized minimax | Cache exact position evaluations |
| Symmetry minimax | Canonicalize the eight rotations/reflections for the cache |
| Monte Carlo tree search | UCT selection, expansion, rollout, backpropagation |
| Random | Uniform random legal move baseline |
| Q-learning | Train a discounted action-value table against random opponents |

Q-learning is available after training in the current session. Approximate agents are not guaranteed to be unbeatable.

## Installation

```powershell
git clone https://github.com/thisisjeshu/ai-tictactoe-engine.git
cd ai-tictactoe-engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

Use `streamlit==1.54.0` in requirements.txt.

## Run automated engine tests

```powershell
python -m unittest test_engine -v
```

## Interpreting performance

A full-depth, center-first search from the empty board in the implemented engines produced:

| Exact engine | Search calls |
|---|---:|
| Minimax | 549,946 |
| Alpha-beta pruning | 16,554 |
| Memoized minimax | 16,168 |
| Symmetry minimax | 2,271 |

All four predicted a draw with optimal play. Search calls include cache hits and the shared root. Timing depends on the device. MCTS counts created search-tree nodes and simulations instead; its values are reward estimates, not exact utilities. The benchmark displays these distinctions.

The trace records actual events through the first three plies with a 700-event cap, rather than rendering every branch of the potentially enormous tree. Repeated states may appear in uncached search.

The learning table is held in the Streamlit session and can be exported as JSON. A separate evaluation uses 60 games against random and 60 against an optimal policy, with alternating sides. Training outcomes and evaluation outcomes are distinct.

## References and further study

- [Stanford game-search example](https://theory.stanford.edu/~blynn/play/tictactoe.html)
- [University of Maryland MCTS demonstration](https://terpconnect.umd.edu/~mfu/demo/index.html)
- [Minimax tree with symmetry reduction](https://amoretti86.github.io/ai-spring2026/visualizations/tictactoe_minimax_tree.html)

These resources informed the choice of features. The application and implementations are original.

## Author

Kolla Jeshurun
