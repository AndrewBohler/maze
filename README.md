# maze

Generate and solve 2D mazes in Python with optional live pygame visualization.

Inspired by this Computerphile video:

[![Maze Solving - Computerphile](https://img.youtube.com/vi/rop0W4QDOUI/hqdefault.jpg)](https://youtu.be/rop0W4QDOUI)

## Install

```sh
uv sync
```

Dependencies:
- [NumPy](https://numpy.org/)
- [pygame-ce](https://pyga.me/) (drop-in pygame fork; SDL preinstalled wheels)

## Run

```sh
uv run python main.py [options]
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `-s`, `--size N` | `10` | NxN maze dimension |
| `-g`, `--genstyle STYLE` | `depth_first_search` | `default`, `depth_first_search`, `random tiles`, `random walls` |
| `-p`, `--progress STYLE` | `path` | `path`, `bar`, `node_count`, `pygame` |
| `-n`, `--iterations N` | `1` | Number of mazes to generate and solve; `0` = infinite |
| `-d`, `--delay SEC` | `0.0` | Seconds to sleep per solver step (slow down visualization) |

### Examples

Solve a 30×30 maze with the pygame display, one step every 10 ms:

```sh
uv run python main.py -s 30 -p pygame -d 0.01
```

Run an infinite loop of 250x250 mazes in pygame, one step every 1 ms:

```sh
uv run python main.py -s 250 -p pygame -n 0 -d 0.001
```

## How it works

- **Generation:** depth-first search carves single-cell paths through a wall grid.
- **Pathfinding:** maze tiles are collapsed into a node graph (corners + dead ends + start/end). A recursive DFS walks the graph until the end is reached.
- **Rendering:** maze tiles are blitted from a numpy color palette to a pygame surface and scaled into the window. Path is drawn at native resolution and scaled to match.
