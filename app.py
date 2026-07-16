import streamlit as st

from ai import ai_move, check_draw, check_win, train_model

st.set_page_config(page_title="Tic-Tac-Toe vs Bayesian AI", page_icon="⭕")


@st.cache_resource
def get_inference_engine():
    return train_model()


def new_game():
    st.session_state.board = [" "] * 9
    st.session_state.winner = None
    st.session_state.game_over = False


if "board" not in st.session_state:
    new_game()

st.title("Tic-Tac-Toe vs Bayesian AI")
st.caption(
    "You're X, the AI is O. The AI scores moves with a Bayesian network trained "
    "on the UCI tic-tac-toe dataset, but occasionally plays a random move — so "
    "it's beatable."
)

infer = get_inference_engine()


def handle_click(i):
    if st.session_state.game_over or st.session_state.board[i] != " ":
        return

    st.session_state.board[i] = "X"
    if check_win(st.session_state.board, "X"):
        st.session_state.winner, st.session_state.game_over = "You", True
        return
    if check_draw(st.session_state.board):
        st.session_state.winner, st.session_state.game_over = "Draw", True
        return

    move = ai_move(st.session_state.board, infer)
    st.session_state.board[move] = "O"
    if check_win(st.session_state.board, "O"):
        st.session_state.winner, st.session_state.game_over = "AI", True
    elif check_draw(st.session_state.board):
        st.session_state.winner, st.session_state.game_over = "Draw", True


for row in range(3):
    cols = st.columns(3)
    for col_idx in range(3):
        i = row * 3 + col_idx
        cell = st.session_state.board[i]
        cols[col_idx].button(
            cell if cell != " " else "​",
            key=f"cell-{i}",
            on_click=handle_click,
            args=(i,),
            use_container_width=True,
        )

if st.session_state.game_over:
    if st.session_state.winner == "Draw":
        st.info("It's a draw!")
    elif st.session_state.winner == "You":
        st.success("You win!")
    else:
        st.error("AI wins!")

st.button("New game", key="new_game", on_click=new_game)
