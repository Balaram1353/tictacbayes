# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

A tic-tac-toe web app (`app.py`, Streamlit) where the AI opponent's move
policy is backed by a discrete Bayesian network trained on the UCI
"tic-tac-toe endgame" dataset (fetched live from a URL, not a local file).
The AI/game logic is factored into `ai.py`, shared by the app and by the
original exploratory notebook (`tic tac toe.ipynb`) the project grew out of.

There is no lint config or automated test suite in this repo. This is a git
repository with two commits by design: the first is the original
hand-written notebook, the second turns it into the Streamlit app — keep
that history intact rather than squashing it.

## Environment

Dependencies (pinned loosely in `requirements.txt`): `streamlit`, `pandas`,
`scikit-learn` (`sklearn.preprocessing.LabelEncoder`), and `pgmpy`
(`pgmpy.models.DiscreteBayesianNetwork`, `pgmpy.inference.VariableElimination`,
`pgmpy.parameter_estimator.DiscreteMLE`). Note `DiscreteMLE` lives under
`pgmpy.parameter_estimator`, not `pgmpy.estimators` — importing it from
`pgmpy.estimators` raises `ImportError` on pgmpy >= 1.1.2.

`pgmpy` is not part of a stock Anaconda install and must be installed
separately.

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit caches the trained model per-session via `st.cache_resource`
(`get_inference_engine` in `app.py`), so the dataset fetch + model fit only
happens once, not on every rerun/click.

To run the original notebook instead: open `tic tac toe.ipynb` in Jupyter and
run its single cell. That cell calls `play_game()` at the bottom of its own
source, which blocks on `input()` in a loop — it starts an interactive
console session immediately and cannot be executed headlessly (e.g. via
`jupyter nbconvert --execute`) without supplying stdin.

## Data dependency

The dataset is pulled directly from
`https://archive.ics.uci.edu/ml/machine-learning-databases/tic-tac-toe/tic-tac-toe.data`
via `pd.read_csv` in `ai.train_model()`, so running either the app or the
notebook requires network access to that URL.

## Architecture

- **`ai.py`** — all model/game logic, framework-agnostic:
  - `train_model()` — loads the UCI CSV, `LabelEncoder`-encodes each column
    (not one-hot), fits a fixed star-topology `DiscreteBayesianNetwork`
    (each of the 9 board cells is a parent of `target`) via `DiscreteMLE`,
    and returns a `VariableElimination` inference engine.
  - `check_win` / `check_draw` — pure board-state helpers operating on a
    9-element list using `' '`/`'X'`/`'O'` as cell values (distinct from the
    `LabelEncoder`-encoded 0/1/2 values used for network inference — the
    `CELL_CODE` dict bridges the two spaces).
  - `ai_move(board, infer, mistake_chance=0.2)` — the AI's move policy, in
    priority order: (0) with `mistake_chance` probability, skip everything
    below and play a random open cell — this is what makes the AI beatable
    rather than optimal; (1) otherwise take an immediate winning move if one
    exists; (2) otherwise block the human's immediate winning move;
    (3) otherwise query the Bayesian network for each open cell's
    probability that the human wins and pick the move that minimizes it.
- **`app.py`** — Streamlit UI. Board state lives in `st.session_state`
  (`board`, `winner`, `game_over`); `handle_click` applies the human's move,
  checks for a win/draw, then calls `ai_move` and checks again. The trained
  inference engine is built once via `get_inference_engine()`
  (`@st.cache_resource`) rather than retrained on every interaction.
- **`tic tac toe.ipynb`** — the original console-based version `app.py`
  replaced; kept as-is for history, not actively maintained in parallel with
  `ai.py`.

When modifying the AI logic, keep in mind the two value spaces in play: raw
`'X'`/`'O'`/`' '` strings for board/game logic vs. `LabelEncoder`-encoded
integers (via `CELL_CODE` in `ai.py`) for anything passed to
`infer.query()` as evidence.
