# LHD

Layer Health Diagnostics, early detection of silent training failures in neural networks

A layer can stop learning during training with no error, while the accuracy still looks normal. With LHD, the weight change, weight norm, gradient norm and dead units of every layer are recorded after each epoch and compared with the range from 20 healthy runs of the same network. When one signal is outside that range for three epochs in a row, the run is stopped and the layer is reported with a probable cause.

## Results

The study was finished in November 2026, with 885 training runs of a fully connected network, a CNN and a character transformer. One fault was planted in each of 470 runs, either a frozen layer or a layer with 10%, 25% or 50% of the units dead. Every detail is in [the paper](https://sohanbhat.me/research/lhd) and [the full report](results/REPORT.md).

| | LHD | Four-signal variant | Accuracy baseline |
|---|---|---|---|
| Detected faulty runs, out of 470 | 459 | 411 | 166 |
| Detected, out of the 105 runs with an accuracy loss of 2 points or more | 105 | 94 | 60 |
| Median detection epoch | 3 | 3 | 6 |
| False positives, out of 150 healthy runs | 6 | 3 | 7 |

The detection rate with LHD was 97.7% on the fully connected network, 95.3% on the CNN and 100% on the transformer, and the correct layer was reported in 452 of the 459 detections. With the accuracy baseline, a run is detected when the validation accuracy is below all 20 healthy runs for three epochs in a row.

I planned and ran the study with four signals, and after examining the missed runs I added a fifth, the share of units dead since before training. The rule for the fifth signal was set on runs that were never scored, but only the four-signal variant is a planned test.

In the CNN run below, the second convolutional layer is frozen, so the weight change is 0 from the first epoch. The run is stopped at epoch 3, while the accuracy is inside the healthy range for all 15 epochs.

![Weight change and validation accuracy of one CNN run with a frozen layer](blog/img/how_lhd_works.png)

## Limits

- LHD is not needed for frozen layers, because with a check for a weight change of exactly zero, all 200 were detected at epoch 1 with no false positives, two epochs before LHD.
- All 11 missed runs had 10% of the units in one layer dead, with an accuracy loss under 2 points in every run.
- Every fault was planted in a small network, with 41,659 to 242,762 parameters, so natural bugs and large networks are still untested.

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

The saved run from the figure can be replayed in a few seconds.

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

The output is `3 conv2 frozen_layer`, and the next step is in `report["check"]`, which is to check that the parameters of this layer are passed to the optimizer.

A PyTorch model on the CPU is watched with three calls in the training loop.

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

The probe batch is a fixed numpy array of inputs, 256 in the study. Each healthy run is recorded with the same three calls on `Recorder(adapter, probe_batch)` from `lhd.recorder` and saved with `recorder.save(path, metadata)`.

## Layout

    src/lhd/           the monitor itself, numpy only
      signals.py         the per-layer signals, four from the study and a fifth added later
      recorder.py        logs every layer's signals each epoch
      baseline.py        healthy band from healthy runs only
      detector.py        fires after `patience` epochs out of band
      diagnosis.py       names the likely cause from the signal pattern
      monitor.py         ties the three together for a live run
      replay.py          runs a saved history through LHD after the fact
      faults.py          plants a frozen layer or dead units
      torch_adapter.py   lets LHD watch any PyTorch model
    src/experiments/   the study
      models.py          CNN, fully connected network, small transformer
      data.py            GTSRB, Fashion-MNIST, Tiny Shakespeare
      train.py           one run with one planted fault
      grid.py            every run in the study and its seed
      run.py             trains the grid in parallel, resumable
      evaluate.py        scores LHD against the accuracy curve
      sweep.py           settings, calibration size, and signal ablations
      analyze.py         writes results/summary.json and results/tables
      figures.py         writes results/figures
      report.py          writes results/REPORT.md
      demo.py            trains live and stops when LHD fires
      never_fired.py     measures the fifth signal on every saved run
      v2.py              scores four signals beside five, into results/v2.json
      blog_demo.py       writes blog/demo.json, the five runs in the blog post's figure
    src/tests/         the tests for the library and the scoring
    results/           every saved run, the tables, figures, and report
    blog/              the blog post

## Where everything is

Every LHD file lives in this folder.

    blog/lhd.md                      the blog post, the short version of the project
    results/REPORT.md                the full report from every run
    results/METHODS.md               the methods record
    results/LHD_data.xlsx            every table in one workbook

## Running the experiments

The experiments use the exact package versions in
`requirements-experiments.txt` on Python 3.10, since PyTorch has no
Intel Mac wheels past 2.2. The core library still needs only numpy.

    make setup
    make test

    make runs       train every run, more than 100 CPU hours, resumable
    make unpack     or skip training and unpack the saved runs
    make results    tables, figures, methods record, and report

Datasets download on first use into `data/`. Each run is saved to
`results/runs/<arch>/<run id>.json`, and finished runs are skipped,
so the runner can be stopped and restarted at any time. The core
phase is the planned study. The more phase adds late faults,
cut gradients, and learning rate blowups. The seeds phase repeats the
core phase's faults on five more seeds.

Finished runs are packed into one compressed file per architecture
with `python -m experiments.bundle`, and the analysis reads those
files when the per run folders are gone. Results land in
`results/REPORT.md`.

## Version 2

The study was planned and run with four signals, and with them 411 of
the 470 broken runs were detected and 3 of 150 healthy runs flagged.
A fifth signal, the share of a layer's units that have been dead since
before training, was added after those results were in. With five
signals 459 of the 470 were detected and 6 of 150 healthy runs flagged.
The signal and its rule were chosen on runs outside the scored ones and
committed before the scored runs were measured, and those runs were then
scored once. Both versions and the limits of the comparison are in the
last section of `results/REPORT.md`.

    python -m experiments.never_fired --workers 8    measure the fifth signal, about nine hours
    python -m experiments.never_fired --pack         pack the measurements for git
    python -m experiments.v2                         score both versions

To watch LHD stop a broken run live:

    python -m experiments.demo --arch cnn --fault frozen --layer conv2

Built by [Sohan Bhat](https://sohanbhat.me/).
