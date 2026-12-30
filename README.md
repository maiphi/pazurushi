# pazurushi

**pazurushi** (パズル師, "puzzle master"), with a hint of ズルし (*zuru shi*, "cheating").

Computer-assisted assembly of large jigsaw puzzles from flatbed scans.
See [docs/plan.md](docs/plan.md).

## Setup

```
uv sync --extra gui
uv run pazurushi reference data/<puzzle>  # optional: stitch reference-*.png (box lid) into reference.png
uv run pazurushi init data/<puzzle>   # create puzzle.toml, then edit it
uv run pazurushi info data/<puzzle>
uv run pazurushi rim data/<puzzle>    # preview the removal of the visible cut edges (automatic in segment)
uv run pytest
uv run ruff check && uv run ruff format --check
```

## Building

After `segment`, `sides`, `match`, `score` and `solve` (and `locate` with a reference image):

```
uv run pazurushi gui data/<puzzle>
```

Decisions are kept in `data/<puzzle>/session.jsonl`.
