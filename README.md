# Nonogram Solver

[![Repo size](https://img.shields.io/github/repo-size/naiputrisan/nonogram-solver)](https://github.com/naiputrisan/nonogram-solver)
[![License](https://img.shields.io/github/license/naiputrisan/nonogram-solver)](https://github.com/naiputrisan/nonogram-solver/blob/main/LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/naiputrisan/nonogram-solver)](https://github.com/naiputrisan/nonogram-solver/commits/main)

A nonogram solver written from scratch for make.fun's
["Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in USDC). It answers a set of 10 puzzles in one run:
`node /bot/main.ts` reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## Practice score

**1,000,000 / 1,000,000** — all 10 practice puzzles solved, every clue
satisfied, in ~7 s on this machine (60 s budget for the whole set).
The two executions write byte-identical output (deterministic).

## How it works

1. **Exact line solving** — forward/backward DP over each line's clue
   blocks, driven to a fixed point by a worklist (propagation). Line
   solving alone cannot finish these puzzles (the generator keeps only
   puzzles it cannot finish), so:
2. **Loopy belief propagation** over the row+column factor graph.
   Messages are log-odds; a factor's message to a cell is the logit of
   the cell's *cavity* marginal from a weighted DP over that line's
   block automaton (the cell's own incoming message excluded, so
   nothing is counted twice). The beliefs account for row and column
   constraints jointly, which single-line marginals cannot do.
3. **Cautious decimation** — fix only cells whose belief is extreme
   (≥ 0.99999 or ≤ 0.00001), propagate, repeat. Extreme beliefs are
   reliable; a wrong fix would poison the rest. If a batch
   contradicts, it is halved (most-confident half) and retried, and
   cells dropped by a halving are banned from later batches, so a
   suspect cell cannot be re-included round after round.
4. **Exact finish** — the remaining "hard core" (typically 100–300
   cells) is solved by cell-DFS with seeded propagation, branching on
   the most-confident remaining cell. If an attempt fails, it retries
   with a stricter threshold (0.999999); if that fails too, it outputs
   the belief-rounded grid so the instance is still answered in the
   stated format.

Deterministic: fixed thresholds, orders and work budgets (node counts),
no clock reads, no randomness. Work is budgeted by node counts, not by
the wall clock, so the two graded executions behave identically.

## Layout

- `main.ts` — the whole solver (single file, plain JavaScript in a
  `.ts` file; Node 22 strips types natively, and plain JS runs as-is).
- `LICENSE` — MIT (the kit starter's licence).

No dependencies, no network, no environment secrets. Everything the
entry runs is in this repository.
