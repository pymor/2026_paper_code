# Some notes on working in this repository

## The pre-commit framework

We make heavy use of the [pre-commit](https://pre-commit.com/) framework to
automatically run several code quality checks (e.g., formatters and linters) on each commit (and aborting the
commit if any of the checks fail).
See our [.pre-commit-config.yaml](https://github.com/pymor/2026_paper_code/blob/main/.pre-commit-config.yaml) for a list of the checks we run.

We recommend using [prek](https://prek.j178.dev/installation/) as a drop-in replacement for pre-commit.
Checks can be manually run with

```bash
prek run -a
```

## Pull request workflow

All changes are made via
[pull requests](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests) - direct pushes to the default branch are not permitted.

1. Create a feature branch from `main`.
2. Make your changes.
3. Ensure pre-commit hooks pass (see [above](#the-pre-commit-framework)).
4. Push and open a PR.

Most of our [Github workflows](workflows/) are designed to also work locally with [act](https://github.com/nektos/act) (for instance via the [GitHub Local Actions VS Code extension](https://sanjulaganepola.github.io/github-local-actions-docs/)).

## Updating the Environment

If `environment.yml` changes, regenerate the lockfile and recreate the environment:

```bash
# Requires [conda-lock](https://github.com/conda/conda-lock#installation)
conda-lock --micromamba -p linux-64
conda-lock render

conda env remove --prefix ./.conda_env
conda create --prefix ./.conda_env --file conda-linux-64.lock
```
