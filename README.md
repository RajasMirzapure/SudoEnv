---
title: SudoEnv
emoji: 🧩
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
license: mit
---

# Sudoku Environment (`sudo-env`)

A Sudoku game environment built on the **OpenEnv / EnvTorch** framework.

## Overview

This environment allows an AI agent to play Sudoku by placing numbers on a 9×9 board. The agent receives rewards for valid moves and penalties for illegal ones.

## Project Structure

```
sudo-env/
├── __init__.py           # Exports SudoEnv, SudoAction, SudoObservation, SudoState
├── models.py             # Action, Observation, State definitions
├── client.py             # SudoEnv client implementation
├── inference.py          # Asynchronous evaluation script for OpenEnv
├── openenv.yaml          # Environment metadata and task definitions
├── Dockerfile            # Docker image definition (root)
├── pyproject.toml        # Project metadata and dependencies
└── server/
    ├── __init__.py
    ├── environment.py    # Sudoku game logic
    └── app.py            # FastAPI application
```

## Quick Start

### Running Locally

```bash
# Activate the virtual environment
source hack/bin/activate

# Run the server
python -m server.app
```

The server will start at `http://localhost:8000`.

### Using Docker

```bash
# Build the image
docker build -f server/Dockerfile -t sudo-env .

# Run the container
docker run -p 8000:8000 sudo-env
```

### Using the Client

```python
from sudo_env import SudoEnv, SudoAction

# Connect to the server
with SudoEnv(base_url="http://localhost:8000") as client:
    # Reset the environment
    result = client.reset()
    print(result.observation.board)
 
    # Make a move (row=0, column=0, value=5)
    result = client.step(SudoAction(row=0, column=0, value=5))
    print(f"Reward: {result.reward}, Done: {result.done}")
```

## Game Rules

- The agent places a number (1–9) at a given `(row, column)` on the board.
- **Valid move**: The number doesn't violate Sudoku row, column, or 3×3 box rules → `+0.1` reward.
- **Illegal move**: Overwriting a starting clue or breaking Sudoku rules → `-1.0` reward and a strike.
- **3 strikes** → Episode ends.
- **Puzzle solved** (all cells filled) → `+1.0` reward.
- **Max 200 steps** per episode.

## Models

| Model | Fields |
|---|---|
| `SudoAction` | `row: int`, `column: int`, `value: int` |
| `SudoObservation` | `board: List[List[int]]`, `legal_actions: List[List[int]]` |
| `SudoState` | `board`, `initial_board`, `step_count` |
