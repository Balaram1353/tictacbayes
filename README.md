# Tic-Tac-Toe vs Bayesian AI

A playable tic-tac-toe web app where the opponent is driven by a discrete
Bayesian network trained on the [UCI tic-tac-toe endgame dataset](https://archive.ics.uci.edu/dataset/101/tic+tac+toe+endgame).

This started as a small exploratory notebook (`tic tac toe.ipynb`) experimenting
with `pgmpy` Bayesian networks on the dataset, then grew into a proper
[Streamlit](https://streamlit.io/) web app (`app.py`) that anyone can play in
a browser.

## How the AI plays

On each of its turns, the AI:

1. Takes an immediate win if one is available.
2. Otherwise blocks the human's immediate winning move.
3. Otherwise queries the Bayesian network for the move that minimizes the
   human's predicted win probability.

To keep it beatable rather than perfect, the AI also has roughly a 20% chance
per turn of ignoring all of that and just playing a random open cell instead.

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run trains the model by pulling the dataset live from UCI, so it
needs network access; Streamlit caches the trained model afterward so it only
retrains once per server session.

## Project layout

- `app.py` — Streamlit UI: renders the board, handles clicks, drives turns.
- `ai.py` — model training, win/draw checks, and the AI move policy. Shared
  by the app and usable standalone.
- `tic tac toe.ipynb` — the original exploratory notebook this app grew out of.
