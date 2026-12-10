"""Sparse tabular Q-Learning agent with deterministic RNG and safe JSON models."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .env import ACTIONS
from .limits import MAX_Q_STATES, MAX_Q_MODEL_BYTES
from .state_encoder import ENCODER_VERSION, SUPPORTED_ENCODERS, fields_for_encoder, valid_state

MODEL_SCHEMA = "ai-tetris-tabular-q-v3-r3"
MAX_STATES = MAX_Q_STATES  # hard safety cap
MAX_MODEL_BYTES = MAX_Q_MODEL_BYTES  # bound untrusted JSON loading


def _real(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


class QLearningAgent:
    """Q(s,a) is held in a sparse dict: discrete state -> 8 action values.

    Unseen states have eight zero Q-values.  Ties are broken by a seeded RNG
    rather than always selecting the first action ("noop").
    """

    def __init__(self, *, alpha: float = 0.15, gamma: float = 0.95,
                 seed: int = 42, encoder_version: str = ENCODER_VERSION) -> None:
        if not _real(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0,1]")
        if not _real(gamma) or not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0,1]")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if encoder_version != ENCODER_VERSION:
            raise ValueError("Unknown Q-Learning state encoder")
        self.encoder_version = encoder_version
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.seed = seed
        self.rng = random.Random(seed)
        self.q_table: dict[tuple[int, ...], list[float]] = {}
        self.updates = 0

    def _values(self, state: tuple[int, ...]) -> list[float]:
        if not valid_state(state, version=self.encoder_version):
            raise ValueError("Invalid discrete state")
        return self.q_table.get(state, [0.0] * len(ACTIONS))

    def choose_action(self, state: tuple[int, ...], *, epsilon: float = 0.0,
                      rng: random.Random | None = None,
                      allowed_actions: tuple[str, ...] | None = None) -> str:
        if not _real(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0,1]")
        values = self._values(state)
        random_source = self.rng if rng is None else rng
        if not allowed_actions or any(a not in ACTIONS for a in allowed_actions):
            raise ValueError('A nonempty legal action mask is required')
        if random_source.random() < epsilon:
            return random_source.choice(allowed_actions)
        maximum = max(values[ACTIONS.index(a)] for a in allowed_actions)
        candidates = [ACTIONS.index(a) for a in allowed_actions if values[ACTIONS.index(a)] == maximum]
        return ACTIONS[random_source.choice(candidates)]

    def update(self, state: tuple[int, ...], action: str, reward: float,
               next_state: tuple[int, ...], *, terminated: bool,
               next_allowed_actions: tuple[str, ...] | None = None) -> float:
        if action not in ACTIONS:
            raise ValueError("Unknown action")
        if not _real(reward):
            raise ValueError("reward must be finite")
        if type(terminated) is not bool:
            raise ValueError("terminated must be boolean")
        if (not valid_state(state, version=self.encoder_version)
                or not valid_state(next_state, version=self.encoder_version)):
            raise ValueError("Invalid discrete state")
        if not terminated:
            if (not isinstance(next_allowed_actions, tuple) or not next_allowed_actions
                    or len(set(next_allowed_actions)) != len(next_allowed_actions)
                    or any(a not in ACTIONS for a in next_allowed_actions)):
                raise ValueError("next_allowed_actions must be a nonempty tuple of distinct actions")
        if state not in self.q_table:
            if len(self.q_table) >= MAX_STATES:
                raise MemoryError(f"Q-Table exceeded {MAX_STATES} unique states")
            self.q_table[state] = [0.0] * len(ACTIONS)
        values = self.q_table[state]
        position = ACTIONS.index(action)
        if terminated:
            next_best = 0.0
        else:
            next_values = self._values(next_state)
            next_best = max(next_values[ACTIONS.index(a)] for a in next_allowed_actions)
        td_target = reward + self.gamma * next_best
        td_error = td_target - values[position]
        updated = values[position] + self.alpha * td_error
        if not math.isfinite(updated):
            raise FloatingPointError("Q-value overflow")
        values[position] = updated
        self.updates += 1
        return td_error

    def _model_header(self, *, training_config: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(training_config, Mapping):
            raise TypeError("training_config must be a mapping")
        if training_config.get('policy_variant') != 'Q':
            raise ValueError('Current Q policy metadata required')
        return {
            "schema": MODEL_SCHEMA,
            "encoder": self.encoder_version,
            "state_fields": list(fields_for_encoder(self.encoder_version)),
            "actions": list(ACTIONS),
            "alpha": self.alpha,
            "gamma": self.gamma,
            "seed": self.seed,
            "updates": self.updates,
            "training_config": dict(training_config),
        }

    def model_payload(self, *, training_config: Mapping[str, Any]) -> dict[str, Any]:
        return {**self._model_header(training_config=training_config),
                "q_table": [[list(state), values] for state, values in sorted(self.q_table.items())]}

    def save(self, path: str | Path, *, training_config: Mapping[str, Any]) -> Path:
        """Create new JSON file; never overwrite an existing model."""
        path = Path(path)
        if len(self.q_table) > MAX_STATES:
            raise ValueError("Q-Table exceeds state limit")
        encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        header = encoder.encode(self._model_header(training_config=training_config))
        # Keep the existing schema, but serialize one row at a time.
        stream = path.open("xb")
        try:
            with stream:
                written = 0
                def put(text: str) -> None:
                    nonlocal written
                    data = text.encode("utf-8")
                    written += len(data)
                    if written > MAX_MODEL_BYTES:
                        raise ValueError("Model JSON exceeds size limit")
                    stream.write(data)
                put(header[:-1] + ',"q_table":[')
                for index, state in enumerate(sorted(self.q_table)):
                    if index:
                        put(",")
                    put(encoder.encode([state, self.q_table[state]]))
                put("]}\n")
        except BaseException:
            # Only this newly created, incomplete file is removed.
            path.unlink(missing_ok=True)
            raise
        return path

    @classmethod
    def load(cls, path: str | Path) -> tuple["QLearningAgent", dict[str, Any]]:
        """Load only bounded JSON; never execute Python / pickle contents."""
        path = Path(path)
        if path.stat().st_size > MAX_MODEL_BYTES:
            raise ValueError("Model file exceeds size limit")
        with path.open("rb") as stream:
            raw = stream.read(MAX_MODEL_BYTES + 1)
        if len(raw) > MAX_MODEL_BYTES:
            raise ValueError("Model file exceeds size limit")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or payload.get("schema") != MODEL_SCHEMA:
            raise ValueError("Unrecognized Q-Learning model schema")
        if payload.get("encoder") != ENCODER_VERSION or payload.get("state_fields") != list(fields_for_encoder(ENCODER_VERSION)):
            raise ValueError("Incompatible Q-Learning state encoder")
        if payload.get("actions") != list(ACTIONS):
            raise ValueError("Incompatible Q-Learning action order")
        if type(payload.get("updates")) is not int or payload["updates"] < 0:
            raise ValueError("Invalid update count")
        config = payload.get("training_config")
        if not isinstance(config, dict) or config.get('policy_variant') != 'Q':
            raise ValueError("Incompatible Q-Learning policy: current Q required")
        agent = cls(alpha=payload["alpha"], gamma=payload["gamma"], seed=payload["seed"],
                    encoder_version=payload["encoder"])
        rows = payload.get("q_table")
        if not isinstance(rows, list) or len(rows) > MAX_STATES:
            raise ValueError("Invalid Q-Table rows")
        for row in rows:
            if (not isinstance(row, list) or len(row) != 2
                    or not valid_state(row[0], version=agent.encoder_version)):
                raise ValueError("Invalid Q-Table state")
            state, values = tuple(row[0]), row[1]
            if not isinstance(values, list) or len(values) != len(ACTIONS) or not all(_real(v) for v in values):
                raise ValueError("Invalid Q-Table Q-values")
            if state in agent.q_table:
                raise ValueError("Duplicate Q-Table state")
            agent.q_table[state] = [float(v) for v in values]
        agent.updates = payload["updates"]
        return agent, config
