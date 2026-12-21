# puzzled

Computer-assisted assembly of large jigsaw puzzles from flatbed scans.
See [docs/plan.md](docs/plan.md).

## Setup

```
uv sync
uv run puzzled init data/<puzzle>   # create puzzle.toml, then edit it
uv run puzzled info data/<puzzle>
uv run pytest
uv run ruff check && uv run ruff format --check
```
