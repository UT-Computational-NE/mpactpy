# MPACTPy

## Table of Contents
1. [Installation Instructions](#installation-instructions)
2. [Developer Tools](#developer-tools)

## Installation Instructions
### End User Installation
MPACTPy depends on [OpenMC](https://docs.openmc.org) 0.15.2 or later, which is not on PyPI. Create an environment with OpenMC from conda-forge first (Linux and macOS), then install MPACTPy from PyPI:
```bash
conda create -n mpactpy -c conda-forge "openmc>=0.15.2"
conda activate mpactpy
python -m pip install mpactpy
```
### Developer Installation
```bash
python -m pip install -e .[dev]
```
### Testing Installation (Primarily for CI)
```bash
python -m pip install .[test]
```

## Developer Tools
The configuration settings for the developer tools can be found in `path/to/MPACTPy/pyproject.toml`.

### Testing Python code
Execute this line from the `path/to/MPACTPy` directory to run the code's testing
```bash
pytest .
```

### Linting Python code with pylint
Execute this line from the `path/to/MPACTPy` directory to lint the code with [pylint](https://pypi.org/project/pylint/):
```bash
pylint ./mpactpy
```

### Formatting code with black
Execute this line from the `path/to/MPACTPy` directory to automatically format the code to PEP8 standard using [black](https://pypi.org/project/black/):
```bash
black ./mpactpy
```


