# FacadeSeg-RT

Finds the dirty parts of a building facade in photos and drone video, and says whether the dirt is on the
wall, a window or a door, so a cleaning crew knows where to go first.

There is no release yet. To work on the code:

```sh
uv sync --extra cpu --extra train
uv run pytest
```
