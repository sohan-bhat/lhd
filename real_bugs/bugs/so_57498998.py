"""Strange behavior of keras v1.2.2 vs. keras v2+ (HUGE differences in accuracy)

library  Keras
symptom  the same class is predicted for every row, with 35% accuracy against 95% in Keras 1.2.2
kind     batch or epochs
defect   nb_epoch is ignored, so the training ends after one epoch, and the output has a sigmoid
fix      200 epochs under the name epochs, and a softmax output
data     same, the iris table
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = table("iris")
    model = Sequential([
        Input((4,)),
        layers.Dense(8, kernel_initializer="random_normal", activation="relu"),
        layers.Dense(3, kernel_initializer="random_normal", activation="softmax" if fixed else "sigmoid"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        if fixed or epoch == 1:
            passes = 10 if fixed else 1
            model.fit(x, one_hot(y, 3), epochs=passes, batch_size=5, verbose=0, callbacks=[run.batches()])
        else:
            # The training of the post has ended, so there is no gradient and the network stays the same.
            model.zero_grad()
            run.batch()
