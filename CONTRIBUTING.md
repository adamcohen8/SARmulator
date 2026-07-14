# Contributing to SARmulator

Thank you for helping make SARmulator a trustworthy, reusable SAR simulation
and processing library.

## Development setup

SARmulator supports Python 3.11 and newer. Create an isolated environment and
install the package in editable mode:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run the same checks used by continuous integration:

```bash
ruff check .
python -m pytest
python -m build
```

## Proposing changes

Open an issue before a large API or algorithm change so the intended numerical
conventions can be agreed upon first. Small bug fixes and documentation
improvements can go directly to a pull request.

Pull requests should:

- describe the SAR model, convention, or processing stage being changed;
- include a regression test or explain why a test is impractical;
- state units and array shapes in public docstrings;
- preserve deterministic behavior unless randomness is the subject of the change;
- include a reference, derivation, or canonical validation case for numerical changes;
- update `CHANGELOG.md` when user-visible behavior changes.

## Numerical conventions

SI units are used unless an API explicitly says otherwise. Public array shapes
follow the conventions documented in `docs/API.md`. Prefer explicit conversions
at NumPy/JAX boundaries instead of relying on implicit coercion.

Geometric RCS under `sarmulator.experimental` is an approximation, not an
electromagnetic solver. Changes to it must not imply a validation level that the
model has not demonstrated.

## Compatibility

The project is pre-alpha. We still aim to avoid unnecessary breakage. New code
should use the descriptive `simulate_*` names; the research-era `SAR_Sim_*`
aliases remain available for compatibility.

By participating, you agree to follow `CODE_OF_CONDUCT.md`.
