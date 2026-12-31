# LHD: Early Detection of Silent Training Failures in Neural Networks

As models advance, the compute needed for training increases exponentially. Many runs are also experimental, which makes one kind of bug expensive to deal with, namely the silent failure. For instance, a layer in a convolutional neural network may stop learning while the outputs look normal. Layer Health Diagnostics, or LHD, checks each layer during training and stops a run when a layer breaks.

The study was finished in November 2026, and the paper is at [sohanbhat.me/research/lhd](https://sohanbhat.me/research/lhd).

## Results

I trained 885 runs in total and calibrated the healthy ranges of each network on 20 healthy runs. A fault was then injected into 470 runs, 50 held-out healthy runs per network were reserved to measure false positives, and the remaining runs were used to test other kinds of faults.

| | LHD | Four-signal variant | Accuracy baseline |
|---|---|---|---|
| Detected faulty runs, out of 470 | 459 | 411 | 166 |
| Detected, out of the 105 runs with an accuracy loss of 2 points or more | 105 | 94 | 60 |
| False positives, out of 150 healthy runs | 6 | 3 | 7 |

The detection rate was similar across all three networks, with 97.7% on the fully connected network, 95.3% on the CNN, and 100% on the character transformer. In 452 of the 459 detections, or 98%, the reported layer was the layer with the injected fault. The median detection epoch was 3 on every network, which is one fifth of a 15 epoch run and less than one sixth of a 20 epoch run.

Exactly one fault was injected into each faulty run, either a frozen-layer fault or a dead-unit fault. In a frozen-layer fault, the weights of one layer are never updated. In a dead-unit fault, 10%, 25%, or 50% of the units in one layer are forced to an output of zero. For the accuracy baseline, a detection is recorded when validation accuracy is below the lowest healthy value for three consecutive epochs.

I first conducted the entire evaluation with a four-signal variant without the always-dead fraction. After examining the false negatives of that variant, I added the always-dead fraction as the fifth signal. I set the rule for that signal on runs that were never scored, and I then scored every run once more.

## Layer Health Diagnostics

The four stages of LHD are recording, calibration, detection, and diagnosis. During a run, five signals are recorded for each layer after every epoch, namely weight change, gradient norm, weight norm, dead-unit fraction, and always-dead fraction. The output of a dead unit is zero for every input of a fixed probe batch of 256 examples, and an always-dead unit is a unit that was dead before training and at every epoch since.

During calibration, a healthy range is measured for every signal, layer, and epoch on 20 healthy runs of the same network. A detection is raised when a signal is outside the healthy range for three consecutive epochs. The run is then terminated, and the layer is reported together with a probable cause.

One run with a frozen-layer fault in the second convolutional layer of the CNN is shown below. The weight change of that layer is exactly 0 from the first epoch, while validation accuracy is inside the healthy range for the entire run. A detection was raised at epoch 3, and a frozen layer was reported as the cause.

![Weight change and validation accuracy for one CNN run with a frozen layer](blog/img/how_lhd_works.png)

## Limitations

- The full method is not needed for frozen-layer faults. With a zero-change test, in which each layer is checked only for a weight change of exactly zero, all 200 frozen layers were identified at epoch 1 with no false positives, two epochs ahead of LHD.
- The smallest dead-unit fault is below the sensitivity of LHD. All 11 false negatives were runs with a dead-unit fault on 10% of the units in a layer, and the accuracy loss was under 2 points in every one of those runs.
- Every fault in this study was injected and made visible in the recorded signals, so an evaluation on naturally occurring bugs is the next step.
- Every unit in a dead-unit fault was disabled before training, which is the case that the always-dead fraction was designed for. The gain from the fifth signal may therefore be smaller on other bugs.
- No fault was injected into the training data, so label errors and similar data faults are still untested.

## Install

```sh
git clone https://github.com/sohan-bhat/lhd.git
cd lhd
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The library needs only numpy, and PyTorch is needed only for PyTorch models and for the experiments.

## Use

The saved run in the figure can be replayed through LHD in a few seconds.

```python
import gzip
import json

from lhd.baseline import healthy_band
from lhd.replay import replay

runs = [json.loads(line) for line in gzip.open("results/runs/cnn.jsonl.gz")]
healthy = [run["history"] for run in runs if run["metadata"]["role"] == "calibration"]
faulty = next(run for run in runs if run["metadata"]["run_id"] == "cnn-fault-frozen-conv2-s1005")

report = replay(faulty["history"], healthy_band(healthy), margin=0.5, floor=0.05, patience=3)
print(report["epoch"], report["layer"], report["cause"])
```

The output is `3 conv2 frozen_layer`, a detection at epoch 3 in conv2 with a frozen layer reported as the cause.

A PyTorch model on the CPU is watched with three calls in the training loop, and the run is terminated when a detection is raised.

```python
from lhd.baseline import SIGNALS_V2, healthy_band, load_history
from lhd.monitor import Monitor
from lhd.torch_adapter import TorchAdapter

# layer name: (module with the weights, module with the output, unit axis of the output)
adapter = TorchAdapter(model, {
    "conv1": (model.conv1, model.relu1, 1),
    "fc1": (model.fc1, model.relu2, 1),
})
band = healthy_band([load_history(path) for path in healthy_runs], SIGNALS_V2)
monitor = Monitor(adapter, probe_batch, band, margin=0.5, floor=0.05, patience=3)

for epoch in range(1, epochs + 1):
    monitor.start_epoch()
    for x, y in batches:
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        monitor.after_batch()
        optimizer.step()
    report = monitor.end_epoch(epoch, train_accuracy, val_accuracy, seconds)
    if report:
        print(report)
        break
```

Each healthy run for calibration is recorded with the same three calls on `Recorder(adapter, probe_batch)` from `lhd.recorder` and saved with `recorder.save(path, metadata)`.

## Commands

| Command | Result |
|---|---|
| `make setup` | The exact package versions of the study, on Python 3.10 |
| `make test` | Every test |
| `make results` | Every table, figure, and report, rebuilt from the saved runs |
| `make runs` | All 885 runs trained again, 107 CPU hours, safe to stop and restart |

The detections of LHD and the four-signal variant are printed by the first command below in under a minute. With the second, a CNN is trained with a frozen layer and the run is terminated at epoch 3 of 15. Datasets are downloaded to `data/` on first use.

```sh
PYTHONPATH=src .venv-exp/bin/python -m experiments.v2
PYTHONPATH=src .venv-exp/bin/python -m experiments.demo --arch cnn --fault frozen --layer conv2
```

## Code and data

The code, every saved run, and every table of this study are available in this repo.

| Path | Content |
|---|---|
| [src/lhd](src/lhd) | Recording in `recorder.py`, calibration in `baseline.py`, detection in `detector.py`, and diagnosis in `diagnosis.py` |
| [src/experiments](src/experiments) | The experiments, with every run and seed in `grid.py` |
| [src/tests](src/tests) | The tests |
| [results/REPORT.md](results/REPORT.md) | The full report, with 22 figures |
| [results/METHODS.md](results/METHODS.md) | The methods record |
| [results/LHD_data.xlsx](results/LHD_data.xlsx) | Every table in one workbook |
| [results/runs](results/runs) | Every saved run |
| [blog/lhd.md](blog/lhd.md) | The blog post |

MIT licensed. Built by [Sohan Bhat](https://sohanbhat.me/).
