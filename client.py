from __future__ import annotations

from typing import Any, Dict, TYPE_CHECKING

from openenv.core.client_types import StepResult
from openenv.core.env_client import EnvClient

from .models import SudoAction, SudoObservation, SudoState

if TYPE_CHECKING:
    from openenv.core.containers.runtime import ContainerProvider


class SudoEnv(EnvClient[SudoAction, SudoObservation, SudoState]):

    def _step_payload(self, action: SudoAction) -> Dict[str, Any]:

        return {
            "row": action.row,
            "column": action.column,
            "value": action.value,
        }

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[SudoObservation]:
       
        obs_data = payload.get("observation", {})

        observation = SudoObservation(
            board=obs_data.get("board", [[0] * 9 for _ in range(9)]),
            legal_actions=obs_data.get("legal_actions", []),
            done=payload.get("done", False),
            reward=payload.get("reward", 0.0),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> SudoState:

        return SudoState(
            episode_id=payload.get("episode_id", ""),
            board=payload.get("board", [[0] * 9 for _ in range(9)]),
            initial_board=payload.get("initial_board", [[0] * 9 for _ in range(9)]),
            step_count=payload.get("step_count", 0),
        )