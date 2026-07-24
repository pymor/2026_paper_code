# Data-Driven Model Order Reduction with pyMOR (companion code)

This repository contains the companion code to the publication

```text
Data-Driven Model Order Reduction with pyMOR (2026)
```

by

- Hendrik Kleikamp (<https://orcid.org/0000-0003-1264-5941>)
- Petar Mlinarić (<https://orcid.org/0000-0002-9437-7698>)
- Stephan Rave (<https://orcid.org/0000-0003-0439-7212>)
- Felix Schindler (<https://orcid.org/0000-0003-1582-7118>)

[![DOI](https://sandbox.zenodo.org/badge/DOI/10.5072/zenodo.568476.svg)](https://handle.test.datacite.org/10.5072/zenodo.568476) [![REUSE status](https://api.reuse.software/badge/github.com/pymor/2026_paper_code)](https://api.reuse.software/info/github.com/pymor/2026_paper_code)

## Reproducing results from the paper

### Generating the figures and tables

Compiling the LaTeX files in [figures/](figures/) will take the current [output/](output/) data into account and generate PDF files.
This repository already contains the reference PDFs generated for the publication.

Re-compiling the LaTeX files will re-generate similar PDFs.
After [getting started](#getting-started) (and optionally [running the code](#running-the-code)), run

```bash
source 01_activate_env.bash
bash 03_generate_figures_from_output.bash
```

to re-generate new [figures/](figures/) PDFs.

### Running the code

Running the Python scripts in [code/](code/) will generate the [output/](output/) data.
This repository already contains the reference data generated for the publication.

Re-running the script will re-generate similar data, though timings and speedup may differ.
After [getting started](#getting-started), run

```bash
source 01_activate_env.bash
bash 02_generate_output_from_code.bash
```

to re-generate new [output/](output/) data.

> Note, that we're running all experiments sequentially with MKL compatibility flags for numerical reproducability (see the [02_generate_output_from_code.bash](02_generate_output_from_code.bash) script).
> Running them required around 52GB of memory and 150h of time on our target hardware (see for instance [figures/NOTES.md](figures/NOTES.md))!
> See [the section on quick tests](#quick-tests) on how to run coarse experiments with lower requirements.

## Getting started

We support two setups:

- [**native execution**](#native-execution) runs the code on the machine as-is

- [**dockerised execution**](#dockerised-execution) runs the code inside a fixed docker environment

Both require this repository to be checked out:

```bash
git clone https://github.com/pymor/2026_paper_code.git
```

### Native Execution

This requires an x86_64 system with a [Bash](https://en.wikipedia.org/wiki/Bash_(Unix_shell)) shell and [`curl`](https://curl.se/) (or [`wget`](https://en.wikipedia.org/wiki/Wget)).

#### Initial Setup

With bash and curl present, execute:

```bash
cd 2026_paper_code
bash 00_setup.bash
```

This downloads Miniforge, installs it locally, creates the conda environment from the
lockfile, and verifies all imports. While this is enough to [run the code](#running-the-code),
you will also need `latexmk`, `texlive-fonts-recommended`, `texlive-latex-extra`,
`texlive-luatex`, `texlive-pictures` to [generate the figures and tables](#generating-the-figures-and-tables)
(these are package names to `sudo apt-get install -y --no-install-recommends` on Debian-based systems,
see also [our Dockerfile](docker/Dockerfile)).

#### Quick Sanity Checks

We ship tests which execute the code on a simplified setup and compare the output against expected results.
See [tests/README.md](tests/README.md) for more information.
Execute

```bash
cd 2026_paper_code
pytest -v
```

#### Subsequent Sessions

Each time you open a new shell:

```bash
cd 2026_paper_code
source 01_activate_env.bash
```

### Dockerised Execution

This requires an x86_64 system with [rootless Docker](https://docs.docker.com/engine/security/rootless/) or [rootless Podman](https://github.com/podman-container-tools/podman/blob/main/docs/tutorials/rootless_tutorial.md) installed and configured.
See [docker/README.md](docker/README.md) for more information.

#### Initial Setup

With rootless docker or podman, execute

```bash
cd 2026_paper_code
docker compose -f docker/docker-compose.yml build
```

to build the image locally, or

```bash
cd 2026_paper_code
docker compose -f docker/docker-compose.yml pull
```

to instead pull the latest image.

#### Quick Sanity Checks

We ship tests which execute the code on a simplified setup and compare the output against expected results.
See [tests/README.md](tests/README.md) for more information.
Execute

```bash
cd 2026_paper_code
docker compose -f docker/docker-compose.yml run --rm dev pytest -v
```

#### Subsequent Sessions

Prepend all `COMMAND`s with:

```bash
docker compose -f docker/docker-compose.yml run --rm dev COMMAND
```

This will mount the projects directory inside the container, source the env and run `COMMAND`.
Sourcing the `01_activate_env.bash` is thus _not_ required in this execution mode.

## Quick tests

We support running coarse experiments with `QUICKTEST=1` to roughly reproduce the behaviour of the `code/` with lower compute requirements.

> Note: this required around 11GB of memory and 5.5h of time on a consumer Notebook with a 12th Gen Intel(R) Core(TM) i7-12800H CPU.

- In [native mode](#native-execution):

   ```bash
   source 01_activate_env.bash
   QUICKTEST=1 bash 02_generate_output_from_code.bash
   QUICKTEST=1 bash 03_generate_figures_from_output.bash
   ```

- In [dockerised mode](#dockerised-execution):

   ```bash
   QUICKTEST=1 docker compose -f docker/docker-compose.yml run --rm dev bash 02_generate_output_from_code.bash
   QUICKTEST=1 docker compose -f docker/docker-compose.yml run --rm dev bash 03_generate_figures_from_output.bash
   ```

This should leave you with `output/` and `figures/` that display a similar behaviour to the published ones.

> Note that there are significant differences in some figures:
>
> - figures/fig_dmd_evals_errors.pdf might not reproduce the eigenvalues
> - figures/fig_solution_outputs.pdf suffers from the shorter `T=0.5` (as opposed to `T=8`)
>
> Also note that running the quick tests will change the existing `output/` and `figures/` and add new files (due to changed filenames).
> To discard these changes and revert back to the reference state, use:
>
> - `git restore output figures`
> - `git clean -xdf output figures`

## License

Different parts of this repository are released under different licenses,
appropriate to the type of content:

| Content                                             | License        | File                               |
| --------------------------------------------------- | -------------- | ---------------------------------- |
| [code/](code/) — Python source code                 | BSD-2-Clause   | [code/LICENSE](code/LICENSE)       |
| [output/](output/) — computed numerical results     | CC0-1.0        | [output/LICENSE](output/LICENSE)   |
| [figures/](figures/) — LaTeX figures, plots, tables | CC-BY-4.0      | [figures/LICENSE](figures/LICENSE) |

Everything else — the repository infrastructure such as the top-level Bash
scripts (`*.bash`), the Docker setup ([docker/](docker/)), the GitHub Actions
workflows ([.github/](.github/)), the test suite ([tests/](tests/)) and the
configuration/lock files — is also released under **BSD-2-Clause**, the same
license as the code; see the top-level [LICENSE](LICENSE).

The `code/` license matches that of [pyMOR](https://github.com/pymor/pymor),
on which this code builds. Some files under `figures/` are third-party logos or
publisher-provided typesetting resources that are **not** covered by CC-BY-4.0;
see [figures/LICENSE](figures/LICENSE) for details.
