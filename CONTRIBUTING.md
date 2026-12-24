# Contributing to MARLIN

Questions, bug reports and ideas are welcome as GitHub issues. A bug report
needs the scenario file, the command and the whole error message.

## Set-up

```bash
git clone https://github.com/clarkphd/marlin-rl.git
cd marlin-rl
python -m venv .venv && source .venv/bin/activate
pip install -e ".[pe,rl,plot,dev]"
pytest -m "not slow"
```

## Before a pull request

```bash
black src tests
ruff check src tests
mypy
pytest
python tools/check_licences.py      # only if you add a dependency
```

* A new part comes with a test against something known: a closed form, a
  published benchmark or another solver.
* Give every physical constant its unit and its source in the code.
* If behaviour changes, change the matching file in `openspec/specs/` in the
  same commit.
* Dependencies must have a permissive licence.

[docs/extending.md](docs/extending.md) shows how to write a part, and
[docs/architecture.md](docs/architecture.md) how the pieces fit together. Many
extensions work well as a separate package that MARLIN finds when it is
installed, with no pull request needed.

## The `papers/` folder

Code in `papers/environment`, `papers/curriculum` and `papers/thesis` is a
record: it is the version that produced the published results. It is changed
only to keep it running or to correct an error in it. New work belongs in `src/`.
