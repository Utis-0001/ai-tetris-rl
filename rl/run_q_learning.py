"""Train, evaluate, save and reload the first tabular Q-Learning Tetris agent.

No pygame / torch / gymnasium dependency.  All output is opt-in (--out),
under an unused directory inside training_outputs/.  No existing results
are overwritten.  Standalone evaluation uses held-out Tetris seeds.

Examples:
  python -m rl.run_q_learning --episodes 200 --eval-episodes 30 --seed 42
  python -m rl.run_q_learning --episodes 500 --seed 42 --out training_outputs/ql_A1
  python -m rl.run_q_learning --mode eval --model training_outputs/ql_A1/model.json --eval-seed 200000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .env import RewardConfig, TetrisEnv
from .limits import MAX_TRAIN_EPISODES, default_epsilon_decay_episodes
from .q_learning import QLearningAgent
from .random_agent import RandomAgent
from .state_encoder import ENCODER_VERSION, encode_state

EXPERIMENT_VERSION = "tetris-stage593-q-learning-v3"
TRAIN_FIELDS = (
    "episode", "environment_seed", "epsilon", "score", "lines", "pieces",
    "steps", "total_reward", "reward_shaping", "reward_terminal", "discounted_terminal", "reward_efficiency", "discounted_efficiency", "cycle_revisits", "idle_no_progress_steps", "discounted_reward", "discounted_task_reward", "terminated", "truncated", "unique_states", "q_updates",
)
EVAL_FIELDS = (
    "episode", "environment_seed", "score", "lines", "pieces", "steps",
    "total_reward", "reward_shaping", "reward_terminal", "discounted_terminal", "reward_efficiency", "discounted_efficiency", "cycle_revisits", "idle_no_progress_steps", "discounted_reward", "discounted_task_reward", "terminated", "truncated",
)


def _real(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class TrainingOptions:
    episodes: int = 200
    eval_episodes: int = 30
    seed: int = 42
    eval_seed: int = 1_000_000
    alpha: float = 0.15
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int | None = None
    max_steps: int = 3000
    frame_dt: float = 0.1

    def __post_init__(self) -> None:
        if self.epsilon_decay_episodes is None:
            object.__setattr__(self, 'epsilon_decay_episodes', default_epsilon_decay_episodes(self.episodes))
        for key in ("episodes", "eval_episodes", "epsilon_decay_episodes", "max_steps"):
            value = getattr(self, key)
            limit = MAX_TRAIN_EPISODES if key in ("episodes", "epsilon_decay_episodes") else 1_000_000
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f"{key} must be an integer from 1 to {limit:,}")
        for key in ("seed", "eval_seed"):
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer")
        if not _real(self.alpha) or not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0,1]")
        if not _real(self.gamma) or not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0,1]")
        if not all(_real(v) and 0 <= v <= 1 for v in (self.epsilon_start, self.epsilon_end)):
            raise ValueError("epsilon must be in [0,1]")
        if self.epsilon_end > self.epsilon_start:
            raise ValueError("epsilon_end cannot exceed epsilon_start")
        if not _real(self.frame_dt) or not 0 < self.frame_dt <= 0.25:
            raise ValueError("frame_dt must be finite and in (0,0.25]")
        # Never evaluate on a training piece-sequence seed; avoids leakage.
        train_min, train_max = self.seed, self.seed + self.episodes - 1
        eval_min, eval_max = self.eval_seed, self.eval_seed + self.eval_episodes - 1
        if train_min <= eval_max and eval_min <= train_max:
            raise ValueError("Training and evaluation seed ranges must not overlap")

    def epsilon_at(self, episode_index: int) -> float:
        if type(episode_index) is not int or episode_index < 0:
            raise ValueError("episode index must be non-negative integer")
        progress = min(1.0, episode_index / self.epsilon_decay_episodes)
        return self.epsilon_start + progress * (self.epsilon_end - self.epsilon_start)


def _episode_summary(*, episode: int, seed: int, env: TetrisEnv,
                     reward: float, terminated: bool, truncated: bool) -> dict[str, Any]:
    return {
        "episode": episode, "environment_seed": seed,
        "score": env.game.score, "lines": env.game.lines, "pieces": env.game.pieces,
        "steps": env.steps, "total_reward": round(reward, 6),
        "reward_shaping": round(env.shaping_total, 6),
        "reward_terminal": round(env.terminal_total, 6),
        "discounted_terminal": round(env.discounted_terminal, 6),
        "reward_efficiency": round(env.efficiency_total, 6),
        "discounted_efficiency": round(env.discounted_efficiency, 6),
        "cycle_revisits": env.cycle_count,
        "idle_no_progress_steps": env.idle_count,
        "discounted_reward": round(env.discounted_reward, 6),
        "discounted_task_reward": round(env.discounted_task_reward, 6),
        "terminated": terminated, "truncated": truncated,
    }


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "episodes": len(rows),
        "mean_score": round(statistics.mean(r["score"] for r in rows), 3),
        "mean_lines": round(statistics.mean(r["lines"] for r in rows), 3),
        "mean_pieces": round(statistics.mean(r["pieces"] for r in rows), 3),
        "mean_steps": round(statistics.mean(r["steps"] for r in rows), 3),
        "mean_reward": round(statistics.mean(r["total_reward"] for r in rows), 3),
        "terminated_count": sum(r["terminated"] for r in rows),
        "truncated_count": sum(r["truncated"] for r in rows),
        "episodes_with_lines": sum(r["lines"] > 0 for r in rows),
    }


def train_q_learning(options: TrainingOptions, *, report_every: int = 0) -> tuple[QLearningAgent, list[dict[str, Any]], dict[str, Any]]:
    """Train without output files; return trained agent and per-episode data."""
    if type(report_every) is not int or report_every < 0:
        raise ValueError("report_every must be a non-negative integer")
    env = TetrisEnv(max_steps=options.max_steps, frame_dt=options.frame_dt, gamma=options.gamma)
    agent = QLearningAgent(alpha=options.alpha, gamma=options.gamma, seed=options.seed + 10_000_000)
    rows: list[dict[str, Any]] = []
    for index in range(options.episodes):
        env_seed = options.seed + index
        epsilon = options.epsilon_at(index)
        obs, _ = env.reset(seed=env_seed)
        total_reward = 0.0
        while True:
            state = encode_state(obs, version=agent.encoder_version)
            action = agent.choose_action(state, epsilon=epsilon,
                                         allowed_actions=env.game.legal_actions())
            obs, reward, terminated, truncated, _ = env.step(action)
            # Time-limit truncation may bootstrap (underlying MDP continues).
            # True game-over termination does not bootstrap.
            agent.update(state, action, reward,
                         encode_state(obs, version=agent.encoder_version), terminated=terminated,
                         next_allowed_actions=env.game.legal_actions() if not terminated else None)
            total_reward += reward
            if terminated or truncated:
                row = _episode_summary(episode=index + 1, seed=env_seed,
                                       env=env, reward=total_reward,
                                       terminated=terminated, truncated=truncated)
                row.update(epsilon=round(epsilon, 6), unique_states=len(agent.q_table), q_updates=agent.updates)
                rows.append(row)
                break
        if report_every and (index + 1) % report_every == 0:
            recent = rows[-report_every:]
            print(f"Training {index + 1}/{options.episodes}: "
                  f"mean_score={statistics.mean(r['score'] for r in recent):.1f}, "
                  f"mean_lines={statistics.mean(r['lines'] for r in recent):.3f}, "
                  f"states={len(agent.q_table)}, epsilon={epsilon:.3f}")
    return agent, rows, _metrics(rows)


def evaluate_policy(agent: QLearningAgent, *, episodes: int, seed: int,
                    max_steps: int = 3000, frame_dt: float = 0.1,
                    baseline: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate without updating Q-table; use identical seeds for baseline."""
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be integer")
    env = TetrisEnv(max_steps=max_steps, frame_dt=frame_dt, gamma=agent.gamma)
    rows = []
    original_states, original_updates = len(agent.q_table), agent.updates
    for index in range(episodes):
        env_seed = seed + index
        obs, _ = env.reset(seed=env_seed)
        # Separate eval-action RNG from training-action RNG; stable after load.
        policy_rng = random.Random(seed + 20_000_000 + index)
        random_agent = RandomAgent(seed + 1_000_000 + index) if baseline else None
        total_reward = 0.0
        while True:
            action = (random_agent.choose_action(obs) if random_agent is not None
                      else agent.choose_action(encode_state(obs, version=agent.encoder_version),
                                               epsilon=0.0, rng=policy_rng,
                                               allowed_actions=env.game.legal_actions()))
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                rows.append(_episode_summary(episode=index + 1, seed=env_seed,
                                             env=env, reward=total_reward,
                                             terminated=terminated, truncated=truncated))
                break
    if len(agent.q_table) != original_states or agent.updates != original_updates:
        raise AssertionError("Evaluation unexpectedly changed Q-Table")
    return rows, _metrics(rows)


def _output_directory(value: str | Path) -> Path:
    """Limit CLI writes to a fresh location under the current project's training_outputs/."""
    root = Path(__file__).resolve().parents[1]
    allowed = (root / "training_outputs").resolve()
    candidate = Path(value)
    candidate = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if candidate == allowed or not candidate.is_relative_to(allowed):
        raise ValueError("--out must be a NEW directory inside training_outputs/")
    return candidate


def export_training(out: str | Path, *, agent: QLearningAgent,
                    options: TrainingOptions, training: list[dict[str, Any]],
                    evaluation: list[dict[str, Any]], baseline: list[dict[str, Any]],
                    summary: dict[str, Any]) -> Path:
    """Never overwrite existing paths.  Only called upon explicit --out."""
    dest = _output_directory(out)
    dest.mkdir(parents=True, exist_ok=False)
    _write_csv(dest / "train_episodes.csv", TRAIN_FIELDS, training)
    _write_csv(dest / "eval_episodes.csv", EVAL_FIELDS, evaluation)
    _write_csv(dest / "random_eval_episodes.csv", EVAL_FIELDS, baseline)
    agent.save(dest / "model.json", training_config={**asdict(options), 'policy_variant': 'Q'})
    with (dest / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return dest


def export_evaluation(out: str | Path, *, rows: list[dict[str, Any]],
                      summary: dict[str, Any]) -> Path:
    dest = _output_directory(out)
    dest.mkdir(parents=True, exist_ok=False)
    _write_csv(dest / "eval_episodes.csv", EVAL_FIELDS, rows)
    with (dest / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return dest


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_training(options: TrainingOptions, *, report_every: int = 0):
    agent, train_rows, train_metrics = train_q_learning(options, report_every=report_every)
    eval_rows, eval_metrics = evaluate_policy(
        agent, episodes=options.eval_episodes, seed=options.eval_seed,
        max_steps=options.max_steps, frame_dt=options.frame_dt,
    )
    baseline_rows, baseline_metrics = evaluate_policy(
        agent, episodes=options.eval_episodes, seed=options.eval_seed,
        max_steps=options.max_steps, frame_dt=options.frame_dt, baseline=True,
    )
    summary = {
        "environment": EXPERIMENT_VERSION,
        "algorithm": "tabular_q_learning",
        "encoder": agent.encoder_version,
        "training_config": asdict(options),
        "q_table_states": len(agent.q_table),
        "q_updates": agent.updates,
        "training": train_metrics,
        "evaluation": eval_metrics,
        "random_baseline_same_seeds": baseline_metrics,
        "evaluation_note": "Greedy epsilon=0, unseen states use seeded random tie-breaks; no Q updates",
    }
    return agent, train_rows, eval_rows, baseline_rows, summary


def _disjoint_seed_ranges(train_seed: int, train_episodes: int,
                          eval_seed: int, eval_episodes: int) -> bool:
    return (train_seed + train_episodes - 1 < eval_seed
            or eval_seed + eval_episodes - 1 < train_seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Tetris Stage 3 Tabular Q-Learning (headless)")
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--model", type=Path, help="Saved model.json (required for eval mode)")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=1_000_000)
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-episodes", type=int, default=None,
                        help="Linear decay duration; defaults to ceil(70%% of training episodes)")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--frame-dt", type=float, default=0.1)
    parser.add_argument("--report-every", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None,
                        help="Optional NEW directory under training_outputs/; never overwrites")
    args = parser.parse_args()
    try:
        if args.out is not None:
            prospective = _output_directory(args.out)
            if prospective.exists():
                raise FileExistsError(f"Output directory already exists: {prospective}")
        if args.mode == "eval":
            if args.model is None:
                parser.error("--mode eval requires --model")
            agent, saved_config = QLearningAgent.load(args.model)
            options = TrainingOptions(**saved_config)
            if not _disjoint_seed_ranges(options.seed, options.episodes,
                                         args.eval_seed, args.eval_episodes):
                raise ValueError("Independent evaluation seeds overlap the training seeds")
            rows, metrics = evaluate_policy(agent, episodes=args.eval_episodes,
                                            seed=args.eval_seed, max_steps=options.max_steps,
                                            frame_dt=options.frame_dt)
            summary = {
                "environment": EXPERIMENT_VERSION,
                "algorithm": "tabular_q_learning",
                "mode": "independent_evaluation",
                "encoder": agent.encoder_version,
                "model_filename": args.model.name,
                "eval_seed": args.eval_seed,
                "eval_episodes": args.eval_episodes,
                "training_config": asdict(options),
                "q_table_states": len(agent.q_table),
                "evaluation": metrics,
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            if args.out is not None:
                directory = export_evaluation(args.out, rows=rows, summary=summary)
                print(f"Results: {directory}")
        else:
            if args.model is not None:
                parser.error("--model is for --mode eval only")
            options = TrainingOptions(
                episodes=args.episodes, eval_episodes=args.eval_episodes,
                seed=args.seed, eval_seed=args.eval_seed, alpha=args.alpha,
                gamma=args.gamma, epsilon_start=args.epsilon_start,
                epsilon_end=args.epsilon_end,
                epsilon_decay_episodes=args.epsilon_decay_episodes,
                max_steps=args.max_steps, frame_dt=args.frame_dt,
            )
            agent, train_rows, eval_rows, baseline_rows, summary = run_training(
                options, report_every=args.report_every,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            if args.out is not None:
                directory = export_training(
                    args.out, agent=agent, options=options, training=train_rows,
                    evaluation=eval_rows, baseline=baseline_rows, summary=summary,
                )
                print(f"Results: {directory}")
    except (ValueError, TypeError, FileExistsError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
