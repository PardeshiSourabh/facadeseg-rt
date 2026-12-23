# Contributing

Bug reports with a photo that fails are the most useful contribution. Only share photos you may publish.

## Set up

```sh
uv sync --extra cpu --extra train     # or --extra gpu on a machine with an NVIDIA card
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
```

All four have to pass before a change is merged. The tests need no dataset and no GPU.

## Rules for data

- Only public datasets with a licence read at the source. Add them to `configs/datasets.toml` with the date
  you checked, and explain what you found in `docs/dataset-audit.md`.
- A dataset derived from another one inherits its limits. List the parent in `derived_from`.
- Never commit images, weights or build output.
- Drawn or generated images are for tests only and never appear in reported results.

## Rules for results

- Report every score beside the majority-class baseline and an off-the-shelf model on the same images.
- Name the hardware for every speed. Desktop figures say desktop.
- Show failures as well as successes.
