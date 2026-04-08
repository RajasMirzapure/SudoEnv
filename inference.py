"""
inference.py — OpenEnv evaluator-compatible inference script.

Connects to the SudoEnv via Docker API, uses the OpenAI client
for all agent decisions, and prints strict [START]/[STEP]/[END] logs.

Required environment variables:
    API_BASE_URL   — LLM API endpoint
    MODEL_NAME     — Model identifier for inference
    HF_TOKEN       — API key for the OpenAI client
"""

import os
import json
import requests
from openai import OpenAI

# ── ENV VARS (REQUIRED by OpenEnv evaluator) ───────────────────────────────

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

# ── OpenAI Client (REQUIRED — used for ALL agent decisions) ────────────────

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN,
)

# ── Environment Server URL (local Docker container) ────────────────────────

ENV_SERVER_URL = os.getenv("ENV_SERVER_URL", "http://localhost:8000")

# ── Task definitions (matching openenv.yaml) ───────────────────────────────

TASKS = {
    "easy": {"difficulty": "easy"},
    "medium": {"difficulty": "medium"},
    "hard": {"difficulty": "hard"},
}


# ── Environment API Client ─────────────────────────────────────────────────

class EnvClient:
    """HTTP client that talks to the SudoEnv FastAPI server."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    def reset(self, config: dict = None) -> dict:
        payload = config if config else {}
        resp = requests.post(f"{self.endpoint}/reset", json=payload)
        resp.raise_for_status()
        return resp.json()["observation"]

    def step(self, action: dict) -> tuple[dict, float, bool, dict]:
        resp = requests.post(f"{self.endpoint}/step", json={"action": action})
        resp.raise_for_status()
        data = resp.json()
        return data["observation"], data["reward"], data["done"], data.get("info", {})


# ── LLM-based Agent (uses OpenAI Client for ALL decisions) ─────────────────

SYSTEM_PROMPT = """You are an expert Sudoku solver.
You will receive the current 9x9 Sudoku board (where 0 indicates an empty cell) and a list of legal actions (empty cell positions).
You must choose ONE legal position and propose a valid number (1-9) to place there that does not violate Sudoku rules.

Respond with EXACTLY one valid JSON action object containing "row" (0-8), "column" (0-8), and "value" (1-9).

IMPORTANT: Respond with ONLY a valid JSON object. No explanation, no markdown, no extra text.
Example: {"row": 0, "column": 0, "value": 5}"""

def build_observation_prompt(obs: dict) -> str:
    """Format the observation into a clear prompt for the LLM."""
    board_str = "\n".join([" ".join([str(val) for val in row]) for row in obs.get("board", [])])
    prompt = f"""Current Sudoku Board (0 means empty):
{board_str}

Legal empty positions (row, column):
{json.dumps(obs.get("legal_actions", []), indent=2)}

Choose one legal empty position and a valid value (1-9). Respond with ONLY the JSON object."""
    return prompt

def llm_agent(obs: dict) -> dict:
    """
    Agent that uses the OpenAI client for every decision.
    Falls back to a safe greedy action if the LLM response can't be parsed.
    """
    prompt = build_observation_prompt(obs)

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=100,
        )

        raw = response.choices[0].message.content.strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()

        action = json.loads(raw)
        
        # Ensure correct types mappings as safety
        return {
            "row": int(action.get("row", 0)),
            "column": int(action.get("column", 0)),
            "value": int(action.get("value", 1))
        }

    except Exception:
        # Fallback: deterministic greedy if LLM fails
        return _fallback_greedy(obs)

def _fallback_greedy(obs: dict) -> dict:
    """Deterministic fallback when LLM response is unparseable."""
    legal = obs.get("legal_actions", [])
    if not legal:
        return {"row": 0, "column": 0, "value": 1}
    first_empty = legal[0]
    return {"row": first_empty[0], "column": first_empty[1], "value": 1}


# ── Main Inference Loop ────────────────────────────────────────────────────

def run_inference():
    env = EnvClient(ENV_SERVER_URL)

    for task_name, task_config in TASKS.items():
        # ── [START] ─────────────────────────────────────────────────────
        print(f"[START] task={task_name} env=SudoEnv model={MODEL_NAME}")

        obs = env.reset(task_config)
        done = False
        step_count = 0
        rewards = []

        while not done:
            action = llm_agent(obs)
            step_count += 1

            obs, reward, done, info = env.step(action)
            rewards.append(reward)

            # ── [STEP] ─────────────────────────────────────────────────
            print(f"[STEP] step={step_count} action={json.dumps(action)} reward={reward:.2f} done={str(done).lower()} error=null")

            # Safety: prevent infinite loops
            if step_count >= 200:
                break

        # ── End of Episode formatting ───────────────────────────────────
        # Success metric: no empty spaces (0s) left on the board
        success = done and sum([row.count(0) for row in obs.get("board", [])]) == 0
        rewards_str = ",".join(f"{r:.2f}" for r in rewards)

        # ── [END] ──────────────────────────────────────────────────────
        print(f"[END] success={str(success).lower()} steps={step_count} rewards={rewards_str}")

if __name__ == "__main__":
    run_inference()
