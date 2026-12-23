# puzzled

Computer-assisted assembly of large jigsaw puzzles from flatbed scans.
See [docs/plan.md](docs/plan.md).

## Setup

```
uv sync --extra gui
uv run puzzled reference data/<puzzle>  # optional: stitch reference-*.png (box lid) into reference.png
uv run puzzled init data/<puzzle>   # create puzzle.toml, then edit it
uv run puzzled info data/<puzzle>
uv run pytest
uv run ruff check && uv run ruff format --check
```

## Building

After `segment`, `sides`, `match`, `score` and `solve` (and `locate` with a reference image):

```
uv run puzzled gui data/<puzzle>
```

Decisions are kept in `data/<puzzle>/session.jsonl`.
