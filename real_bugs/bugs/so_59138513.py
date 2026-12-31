"""Keras sequential model not training (Stuck on the same Accuracy and Loss)

library  Keras
symptom  the loss of 5.3782 and the accuracy of 0.6492 are the same in all 100 epochs
kind     last activation
defect   a softmax on one output, which is always 1
fix      a sigmoid on the last layer
data     same, all 958 final boards of tic-tac-toe, with x as 1 and o as -1
"""
from realbugs.kit import *


LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def final_boards():
    """All boards at the end of a game where x moves first, and 1 when x wins."""
    boards, found = {(0,) * 9}, {}
    for turn in range(9):
        mark, following = 1 if turn % 2 == 0 else -1, set()
        for board in boards:
            for i in range(9):
                if board[i] == 0:
                    new = board[:i] + (mark,) + board[i + 1:]
                    won = any(new[a] == new[b] == new[c] == mark for a, b, c in LINES)
                    if won or turn == 8:
                        found[new] = float(won and mark == 1)
                    else:
                        following.add(new)
        boards = following
    rows = sorted(found)
    return np.array(rows, dtype=np.float32), np.array([found[row] for row in rows], dtype=np.float32)


def program(fixed, run):
    (x, y), (xv, yv) = split(*final_boards(), 0.101)
    model = Sequential([
        Input((9,)),
        layers.Dense(9),
        layers.Dense(64),
        layers.Dense(64),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        model.fit(x, y[:, None], batch_size=32, epochs=5, verbose=0, callbacks=[run.batches()])
