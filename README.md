# LHD: Early Detection of Silent Training Failures in Neural Networks

Layer Health Diagnostics, or LHD, checks each layer during training and stops a run when a layer breaks. The paper is at [sohanbhat.me/research/lhd](https://sohanbhat.me/research/lhd).

![Weight change and validation accuracy for one CNN run with a frozen layer](blog/img/how_lhd_works.png)

## Injected faults

| 885 runs on three networks | LHD | Four-signal variant | Accuracy baseline |
|---|---|---|---|
| Faulty runs detected | 459 of 470 (98%) | 411 of 470 (87%) | 166 of 470 (35%) |
| Frozen layer | 200 of 200 | 200 of 200 | 126 of 200 |
| 10% dead units | 79 of 90 | 51 of 90 | 6 of 90 |
| 25% dead units | 90 of 90 | 79 of 90 | 8 of 90 |
| 50% dead units | 90 of 90 | 81 of 90 | 26 of 90 |
| Fully connected network | 127 of 130 | 109 of 130 | 34 of 130 |
| CNN | 162 of 170 | 132 of 170 | 50 of 170 |
| Character transformer | 170 of 170 | 170 of 170 | 82 of 170 |
| Accuracy loss of 2 points or more | 105 of 105 | 94 of 105 | 60 of 105 |
| Correct layer reported | 452 of 459 | 403 of 411 | none |
| False positives in healthy runs | 6 of 150 (4%) | 3 of 150 (2%) | 7 of 150 (5%) |
| Median detection epoch | 3 | 3 | 6 |

## Real bugs

602 bugs from Stack Exchange posts were rebuilt as small programs, and 546 reproduced the bad training. The [rules](real_bugs/docs/rules.md) were fixed before any run was scored.

| 546 reproduced bugs | LHD | Four-signal variant | Accuracy baseline |
|---|---|---|---|
| Bugs detected | 520 of 546 (95%) | 518 of 546 (95%) | 503 of 546 (92%) |
| Runs with the bug detected | 2,590 of 2,730 (95%) | 2,584 of 2,730 (95%) | 2,504 of 2,730 (92%) |
| False positives in healthy runs | 148 of 2,730 (5%) | 74 of 2,730 (3%) | 105 of 2,730 (4%) |
| Median detection epoch | 3 | 3 | 3 |
| Bugs detected in the first search | 244 of 253 (96%) | 242 of 253 (96%) | 243 of 253 (96%) |
| Programs detected although the score was not lower | 39 of 51 (76%) | 39 of 51 (76%) | 5 of 51 (10%) |

| Kind of bug | Bugs | LHD | Four-signal variant | Accuracy baseline |
|---|---|---|---|---|
| Last activation | 122 | 112 | 110 | 110 |
| Loss | 86 | 81 | 81 | 84 |
| Input scale | 79 | 78 | 78 | 76 |
| Learning rate | 47 | 47 | 47 | 41 |
| Labels | 46 | 42 | 42 | 43 |
| Start weights | 34 | 34 | 34 | 31 |
| Training loop | 24 | 22 | 22 | 23 |
| Other | 23 | 23 | 23 | 23 |
| Optimizer | 21 | 21 | 21 | 20 |
| Hidden activation | 20 | 19 | 19 | 15 |
| Data order | 15 | 14 | 14 | 12 |
| Batch or epochs | 12 | 12 | 12 | 9 |
| Network | 9 | 9 | 9 | 9 |
| Dropout or normalization | 8 | 6 | 6 | 7 |

| Library | Bugs | LHD | Four-signal variant | Accuracy baseline |
|---|---|---|---|---|
| Keras | 271 | 255 | 253 | 243 |
| TensorFlow | 176 | 170 | 170 | 171 |
| PyTorch | 91 | 88 | 88 | 82 |
| Other | 8 | 7 | 7 | 7 |

## Limitations

- The healthy ranges come from 20 healthy runs of the same network, and for a real bug these are runs of the fixed program.
- In the first search every post was read, and there LHD and the accuracy baseline are nearly equal.
- The layers and causes that LHD reported for real bugs were not checked.
- Of the 546 real bugs, 259 use stand-in data. In a check of 120 programs against the posts, 7 broke a rule.
- With a test for a weight change of exactly zero, all 200 frozen layers were identified at epoch 1, two epochs ahead of LHD.

## Install

```sh
git clone https://github.com/sohan-bhat/lhd.git
cd lhd
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Use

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

## Commands

| Command | Result |
|---|---|
| `make setup` | The exact package versions of the study, on Python 3.10 |
| `make test` | Every test of the library |
| `make results` | Every table, figure, and report of the study, rebuilt from the saved runs |
| `make runs` | All 885 runs trained again, 107 CPU hours, safe to stop and restart |

The real bugs need other package versions, on Linux with Python 3.10.

```sh
cd real_bugs
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH=src
python -m pytest
python -m realbugs.score
python -m realbugs.run --only so_48187607 --out new_runs
```

## Files

| Path | Content |
|---|---|
| [src/lhd](src/lhd) | The library |
| [src/experiments](src/experiments) | The experiments with injected faults |
| [results/REPORT.md](results/REPORT.md) | The full report, with 22 figures |
| [results/LHD_data.xlsx](results/LHD_data.xlsx) | Every table of the study in one workbook |
| [results/runs](results/runs) | All 885 runs |
| [real_bugs/bugs](real_bugs/bugs) | The 602 programs |
| [real_bugs/results/bugs.csv](real_bugs/results/bugs.csv) | The result of every real bug |
| [real_bugs/runs](real_bugs/runs) | All 18,060 runs of the real bugs |
| [real_bugs/data](real_bugs/data) | The decision for each of 2,245 posts, the checks, and the authors |
| [blog/lhd.md](blog/lhd.md) | The blog post |

MIT licensed, and the programs in `real_bugs/bugs` are under [CC BY-SA 4.0](real_bugs/LICENSE). Built by [Sohan Bhat](https://sohanbhat.me/).
