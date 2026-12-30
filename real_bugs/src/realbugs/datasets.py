"""Downloads the public datasets once, before the runs start."""

import time

from realbugs.kit import keras

for name in ("mnist", "fashion_mnist", "cifar10", "cifar100", "imdb"):
    for attempt in range(5):
        try:
            getattr(keras.datasets, name).load_data()
            print(name, "is ready")
            break
        except Exception as problem:
            print(name, "failed", problem)
            time.sleep(20)
    else:
        raise SystemExit(f"The dataset {name} could not be downloaded. Start the workflow again.")
