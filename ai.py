"""Bayesian-network AI opponent for tic-tac-toe.

Trains a discrete Bayesian network on the UCI tic-tac-toe endgame dataset and
uses it to score candidate moves. Shared by both the exploratory notebook and
the Streamlit app.
"""
import random

import pandas as pd
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.parameter_estimator import DiscreteMLE
from sklearn.preprocessing import LabelEncoder

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/tic-tac-toe/tic-tac-toe.data"
BOARD_COLUMNS = [
    "top-left", "top-middle", "top-right",
    "middle-left", "middle-middle", "middle-right",
    "bottom-left", "bottom-middle", "bottom-right",
]
CELL_CODE = {"X": 2, "O": 1, " ": 0}
WIN_COMBINATIONS = [
    [0, 1, 2], [3, 4, 5], [6, 7, 8],
    [0, 3, 6], [1, 4, 7], [2, 5, 8],
    [0, 4, 8], [2, 4, 6],
]


def train_model():
    """Fetch the dataset and fit the Bayesian network, returning an inference engine."""
    data = pd.read_csv(DATA_URL, header=None, names=BOARD_COLUMNS + ["target"])
    for col in data.columns:
        data[col] = LabelEncoder().fit_transform(data[col])

    model = DiscreteBayesianNetwork([(col, "target") for col in BOARD_COLUMNS])
    model.fit(data, estimator=DiscreteMLE())
    return VariableElimination(model)


def check_win(board, player):
    return any(
        board[a] == board[b] == board[c] == player
        for a, b, c in WIN_COMBINATIONS
    )


def check_draw(board):
    return all(cell != " " for cell in board)


def winning_line(board, player):
    """Return the winning combo of indices for `player`, or None if there isn't one."""
    for combo in WIN_COMBINATIONS:
        a, b, c = combo
        if board[a] == board[b] == board[c] == player:
            return combo
    return None


def ai_move(board, infer, mistake_chance=0.2):
    """Pick the AI's move.

    With `mistake_chance` probability, play a random open cell instead of the
    best one, so the AI doesn't play perfectly and can be beaten.
    """
    empty_cells = [i for i, cell in enumerate(board) if cell == " "]

    if random.random() < mistake_chance:
        return random.choice(empty_cells)

    for i in empty_cells:
        trial = board.copy()
        trial[i] = "O"
        if check_win(trial, "O"):
            return i

    for i in empty_cells:
        trial = board.copy()
        trial[i] = "X"
        if check_win(trial, "X"):
            return i

    best_move, best_prob = empty_cells[0], 2.0
    for i in empty_cells:
        trial = board.copy()
        trial[i] = "O"
        evidence = {col: CELL_CODE[cell] for col, cell in zip(BOARD_COLUMNS, trial)}
        q = infer.query(variables=["target"], evidence=evidence)
        prob_human_win = q.values[1]
        if prob_human_win < best_prob:
            best_prob, best_move = prob_human_win, i

    return best_move
