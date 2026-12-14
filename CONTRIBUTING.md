# How to Develop for DATAFAKER

## Pre-requisites

Please install the following software on your workstation:

1. [Poetry](https://python-poetry.org/docs/#installation) version 2.2 or newer.
1. [PostgreSQL](https://postgresapp.com).

## Setting up your development environment

1. Clone the GitHub repository:

    ```bash
    git clone https://github.com/SAFEHR-data/datafaker
    ```

1. In the directory of your local copy, create a virtual environment with all `datafaker` dependencies:

    ```bash
    cd datafaker
    poetry install --all-extras
    ```

    *If you don't need to [build the project documentation](#building-documentation-locally), the `--all-extras` option can be omitted.*

1. Install the git hook scripts. They will run whenever you perform a commit:

    ```bash
    poetry run pre-commit install --install-hooks
    ```

    *To execute the hooks before a commit, run `poetry run pre-commit run --all-files`.*

1. If you need (or prefer) to activate the Poetry virtual environment, run:

    ```bash
    poery env activate
    ```

    though it's not mandatory.

## Running unit tests

Executing unit tests is straightforward:

```bash
poetry run pytest -rs
```

If you also want coverage reportng:

```bash
poetry run pytest -rs --cov=datafaker --cov-report=term-missing
```

## Building documentation locally

```bash
cd docs
make html
```

*WARNING: Some systems [won't be able to import the `sphinxcontrib.napoleon` extension](https://github.com/sphinx-doc/sphinx/issues/10378). In that case,
please replace `sphinxcontrib.napoleon` with `sphinx.ext.napoleon` in `docs/source/conf.py`.*
