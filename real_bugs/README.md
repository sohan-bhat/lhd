# lhd-real-bugs

[LHD](https://github.com/sohan-bhat/lhd) on real training bugs from Stack Exchange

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
