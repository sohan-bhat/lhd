# lhd-real-bugs

[LHD](https://github.com/sohan-bhat/lhd) on real training bugs from Stack Exchange

## Results

| 546 reproduced bugs | LHD | Four-signal variant | Accuracy baseline |
|---|---|---|---|
| Bugs detected | 520 of 546 (95%) | 518 of 546 (95%) | 503 of 546 (92%) |
| Runs with the bug detected | 2,590 of 2,730 (95%) | 2,584 of 2,730 (95%) | 2,504 of 2,730 (92%) |
| False positives in healthy runs | 148 of 2,730 (5%) | 74 of 2,730 (3%) | 105 of 2,730 (4%) |
| Median detection epoch | 3 | 3 | 3 |
| Programs detected although the score was not lower | 39 of 51 (76%) | 39 of 51 (76%) | 5 of 51 (10%) |

The healthy ranges come from 20 runs of the fixed program, and every bug is in [results/bugs.csv](results/bugs.csv).

## Install

```sh
git clone https://github.com/sohan-bhat/lhd-real-bugs
cd lhd-real-bugs
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH=src
```

## Commands

```sh
python -m pytest
python -m realbugs.run --only so_48187607
python -m realbugs.run --pilot --out pilot
python -m realbugs.pilot pilot
python -m realbugs.run --workers 4
python -m realbugs.score
```

The rules are in [docs/rules.md](docs/rules.md). The programs in `bugs` are rebuilt from Stack Exchange posts and shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), with the authors of every post in [data/credits.csv](data/credits.csv).
