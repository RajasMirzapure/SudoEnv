
from openenv.core.env_server import Action, Observation, State
from pydantic import Field
from typing import List

class SudoAction(Action):

    row: int
    column: int
    value: int


class SudoObservation(Observation):

    board: List[List[int]] = Field(default_factory=list)
    legal_actions: List[List[int]] = Field(default_factory=list)


class SudoState(State):

    board: List[List[int]] = Field(default_factory=lambda: [[0] * 9 for _ in range(9)])
    initial_board: List[List[int]] = Field(default_factory=lambda: [[0] * 9 for _ in range(9)])
    step_count: int = 0