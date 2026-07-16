import time

import streamlit as st

from ai import ai_move, check_draw, check_win, train_model, winning_line

st.set_page_config(
    page_title="TicTacBayes",
    page_icon="🧠",
    layout="centered",
)

st.markdown(
    """
    <style>
    :root {
        --ttt-accent: #ffb300;
    }

    /* Reclaim vertical space: Streamlit's own chrome and default gaps
       are what force scrolling on a game this short. */
    [data-testid="stHeader"] { display: none; }
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.25rem !important;
        padding-bottom: 1rem !important;
    }
    [data-testid="stVerticalBlock"] {
        gap: 0.5rem !important;
    }

    .ttt-header h1 {
        text-align: center;
        font-size: 1.6rem;
        margin: 0 0 0.15rem 0;
    }
    .ttt-header .vs {
        color: var(--ttt-accent);
        font-weight: 400;
        font-size: 1.1rem;
    }
    .ttt-header p {
        text-align: center;
        opacity: 0.75;
        font-size: 0.85rem;
        max-width: 480px;
        margin: 0 auto;
        line-height: 1.3;
    }
    .ttt-header .tag {
        font-weight: 700;
        padding: 0 2px;
    }

    .score-card {
        text-align: center;
        padding: 0.35rem 0;
        border-radius: 12px;
        background: rgba(127, 127, 127, 0.08);
        border: 1px solid rgba(127, 127, 127, 0.18);
    }
    .score-card .score-num {
        font-size: 1.3rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .score-card .score-label {
        font-size: 0.65rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.65;
    }
    .score-card.win .score-num { color: #2ecc71; }
    .score-card.draw .score-num { color: #f1c40f; }
    .score-card.loss .score-num { color: #e74c3c; }

    .status {
        text-align: center;
        font-size: 1.05rem;
        font-weight: 600;
        padding: 0.15rem 0;
    }
    .status.win { color: #2ecc71; }
    .status.loss { color: #e74c3c; }
    .status.draw { color: #f1c40f; }
    .status.thinking { color: var(--ttt-accent); }

    .st-key-board {
        max-width: 280px;
        margin: 0 auto;
    }
    .st-key-board [data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap !important;
        gap: 0.4rem;
    }
    .st-key-board [data-testid="stColumn"] {
        width: auto !important;
        flex: 1 1 33.33% !important;
        min-width: 0 !important;
    }
    .st-key-board .stButton button {
        height: 74px;
        width: 100%;
        font-size: 1.9rem;
        line-height: 1;
        border-radius: 12px;
        border: 2px solid rgba(127, 127, 127, 0.25);
        background: rgba(127, 127, 127, 0.05);
        transition: transform 0.12s ease, background 0.12s ease, border-color 0.12s ease;
    }
    .st-key-board .stButton button:hover:not(:disabled) {
        transform: scale(1.04);
        border-color: var(--ttt-accent);
        background: rgba(255, 179, 0, 0.12);
    }
    .st-key-board .stButton button:disabled {
        opacity: 1 !important;
        cursor: default;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training the Bayesian network on the UCI dataset...")
def get_inference_engine():
    return train_model()


def new_round():
    st.session_state.board = [" "] * 9
    st.session_state.winner = None
    st.session_state.game_over = False
    st.session_state.ai_thinking = False
    st.session_state.win_line = None
    st.session_state.celebrated = False


if "board" not in st.session_state:
    new_round()
    st.session_state.scores = {"wins": 0, "draws": 0, "losses": 0}

infer = get_inference_engine()

st.markdown(
    """
    <div class="ttt-header">
        <h1>TicTac<span class="vs">Bayes</span></h1>
        <p>You're <span class="tag">❌</span> — the AI is <span class="tag">🔵</span>.
        It scores moves with a Bayesian network trained on real tic-tac-toe
        endgames, but plays a random move about 1 in 5 turns — so it can be beaten.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

scores = st.session_state.scores
score_cols = st.columns(3)
score_cols[0].markdown(
    f'<div class="score-card win"><div class="score-num">{scores["wins"]}</div>'
    f'<div class="score-label">Wins</div></div>',
    unsafe_allow_html=True,
)
score_cols[1].markdown(
    f'<div class="score-card draw"><div class="score-num">{scores["draws"]}</div>'
    f'<div class="score-label">Draws</div></div>',
    unsafe_allow_html=True,
)
score_cols[2].markdown(
    f'<div class="score-card loss"><div class="score-num">{scores["losses"]}</div>'
    f'<div class="score-label">Losses</div></div>',
    unsafe_allow_html=True,
)


def handle_click(i):
    if st.session_state.game_over or st.session_state.ai_thinking:
        return
    if st.session_state.board[i] != " ":
        return

    st.session_state.board[i] = "X"
    if check_win(st.session_state.board, "X"):
        st.session_state.winner = "You"
        st.session_state.win_line = winning_line(st.session_state.board, "X")
        st.session_state.game_over = True
        st.session_state.scores["wins"] += 1
    elif check_draw(st.session_state.board):
        st.session_state.winner = "Draw"
        st.session_state.game_over = True
        st.session_state.scores["draws"] += 1
    else:
        st.session_state.ai_thinking = True


if st.session_state.win_line:
    selectors = ", ".join(f'.st-key-cell-{i} button' for i in st.session_state.win_line)
    st.markdown(
        f"<style>{selectors} {{ background: rgba(255, 179, 0, 0.25) !important; "
        f"border-color: var(--ttt-accent) !important; }}</style>",
        unsafe_allow_html=True,
    )

status = st.empty()

with st.container(key="board"):
    for row in range(3):
        cols = st.columns(3, gap="small")
        for c in range(3):
            i = row * 3 + c
            cell = st.session_state.board[i]
            label = "❌" if cell == "X" else ("🔵" if cell == "O" else "‎")
            with cols[c]:
                with st.container(key=f"cell-{i}"):
                    st.button(
                        label,
                        key=f"btn-{i}",
                        on_click=handle_click,
                        args=(i,),
                        disabled=(cell != " " or st.session_state.game_over or st.session_state.ai_thinking),
                        use_container_width=True,
                    )

if st.session_state.ai_thinking:
    status.markdown('<div class="status thinking">🤔 AI is thinking…</div>', unsafe_allow_html=True)
elif st.session_state.game_over:
    if st.session_state.winner == "Draw":
        status.markdown('<div class="status draw">🤝 It\'s a draw!</div>', unsafe_allow_html=True)
    elif st.session_state.winner == "You":
        status.markdown('<div class="status win">🎉 You win!</div>', unsafe_allow_html=True)
    else:
        status.markdown('<div class="status loss">🤖 AI wins this one!</div>', unsafe_allow_html=True)
else:
    status.markdown('<div class="status">Your move</div>', unsafe_allow_html=True)

if st.session_state.game_over and st.session_state.winner == "You" and not st.session_state.celebrated:
    st.balloons()
    st.session_state.celebrated = True

if st.session_state.ai_thinking:
    with st.spinner("AI is thinking..."):
        time.sleep(0.4)
        move = ai_move(st.session_state.board, infer)
        st.session_state.board[move] = "O"
        if check_win(st.session_state.board, "O"):
            st.session_state.winner = "AI"
            st.session_state.win_line = winning_line(st.session_state.board, "O")
            st.session_state.game_over = True
            st.session_state.scores["losses"] += 1
        elif check_draw(st.session_state.board):
            st.session_state.winner = "Draw"
            st.session_state.game_over = True
            st.session_state.scores["draws"] += 1
        st.session_state.ai_thinking = False
    st.rerun()

with st.sidebar:
    st.subheader("Controls")
    st.button("🔄 New round", on_click=new_round, use_container_width=True)
    if st.button("🗑️ Reset score", use_container_width=True):
        st.session_state.scores = {"wins": 0, "draws": 0, "losses": 0}
        st.rerun()
    st.divider()
    st.caption(
        "The AI scores each move with a Bayesian network trained on the UCI "
        "tic-tac-toe endgame dataset — win/block heuristics come first, then "
        "the network breaks ties. About 1 in 5 turns it ignores all of that "
        "and plays randomly, so it's beatable rather than perfect."
    )
