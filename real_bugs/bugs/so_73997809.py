"""Why is multiple input nn loss is stuck

library  Keras
symptom  the loss is 11.7047 in every epoch, and the prediction is always 0
kind     last activation
defect   a relu on the output of each branch, and nearly all targets are negative
fix      a linear output of each branch
data     same, the 20 rows of the post, rounded to four decimals
"""
from realbugs.kit import *

# The 14 inputs of the post are six different series, and four of these series go into three branches each.
G = np.array("""
1.9146 1.9061 1.7839 1.6135 1.5386 1.5077 1.4772 1.4474 1.4181 1.3895
1.3615 1.3342 1.3075 1.2815 1.1576 0.9367 0.8980 0.8180 0.5511 0.0009
1.3609 1.3758 1.4023 1.3003 1.2390 1.2133 1.1886 1.1653 1.1440 1.1252
1.1091 1.0961 1.0865 1.0805 1.1072 1.5315 1.9742 1.9018 1.2859 0.0021
1.0833 1.0982 1.1543 1.1241 1.1013 1.0923 1.0844 1.0780 1.0734 1.0709
1.0710 1.0737 1.0793 1.0879 1.1815 1.7331 2.2534 2.1733 1.4696 0.0024
1.7710 1.7555 1.5761 1.3564 1.2661 1.2301 1.1955 1.1626 1.1312 1.1016
1.0736 1.0474 1.0229 1.0000 0.9076 0.8282 0.8778 0.8168 0.5511 0.0009
1.7203 1.7224 1.6821 1.5705 1.5115 1.4858 1.4598 1.4336 1.4074 1.3813
1.3553 1.3296 1.3041 1.2790 1.1573 0.9367 0.8980 0.8180 0.5511 0.0009
1.9048 1.8983 1.7830 1.6135 1.5386 1.5077 1.4772 1.4474 1.4181 1.3895
1.3615 1.3342 1.3075 1.2815 1.1576 0.9367 0.8980 0.8180 0.5511 0.0009
""".split(), dtype=np.float32).reshape(6, 20)[[0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5]]
E = np.array("""
4.4613 -2.3341 -10.3788 -13.8748 -14.5349 -14.7050 -14.8214 -14.8896 -14.9148 -14.9029
-14.8575 -14.7822 -14.6812 -14.5572 -13.6536 -10.4391 -7.4653 -5.1740 -3.5250 -0.7889
""".split(), dtype=np.float32)


def program(fixed, run):
    x = tuple(G[:, :, None])
    inputs, outputs = [], []
    for _ in range(14):
        number = Input(shape=(1,))
        h = layers.Dense(128, activation="relu")(number)
        h = layers.Dense(128, activation="relu")(h)
        inputs.append(number)
        outputs.append(layers.Dense(1, activation="linear" if fixed else "relu")(h))
    model = Model(inputs, layers.Add()(outputs))
    model.compile(loss="mse", optimizer="adam")
    # The post has no other rows, so the score uses the rows of the training.
    run.watch(model, x, lambda: minus_error(output(model, x), E))
    for epoch in run.epochs(10):
        model.fit(list(x), E, epochs=10, batch_size=14, verbose=0, callbacks=[run.batches()])
