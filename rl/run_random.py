"""Run a reproducible headless random baseline and optionally export CSV/JSON.

Examples:
    python -m rl.run_random --episodes 10 --seed 42
    python -m rl.run_random --episodes 10 --seed 42 --out training_outputs/stage2_seed42
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

from .env import TetrisEnv
from .random_agent import RandomAgent

CSV_FIELDS = (
    "episode", "environment_seed", "agent_seed", "score", "lines", "pieces",
    "steps", "total_reward", "terminated", "truncated",
)


def run_random_baseline(
    *, episodes: int = 10, seed: int = 42, max_steps: int = 3000,
    frame_dt: float = 0.1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    # Use distinct streams for Tetris pieces and random actions.  The first
    # episode is fully reproducible for any fixed (seed, max_steps, frame_dt).
    env = TetrisEnv(seed=seed, max_steps=max_steps, frame_dt=frame_dt)
    results = []
    for episode in range(episodes):
        env_seed = seed + episode
        agent_seed = seed + 1_000_000 + episode
        agent = RandomAgent(agent_seed)
        obs, _ = env.reset(seed=env_seed)
        total_reward = 0.0
        while True:
            action = agent.choose_action(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                results.append({
                    "episode": episode + 1,
                    "environment_seed": env_seed,
                    "agent_seed": agent_seed,
                    "score": env.game.score,
                    "lines": env.game.lines,
                    "pieces": env.game.pieces,
                    "steps": env.steps,
                    "total_reward": round(total_reward, 6),
                    "terminated": terminated,
                    "truncated": truncated,
                })
                break

    summary = {
        "environment": "tetris-v0.4.0-stage2",
        "agent": "random_weighted",
        "episodes": episodes,
        "base_seed": seed,
        "max_steps": max_steps,
        "frame_dt": frame_dt,
        "mean_score": round(statistics.mean(r["score"] for r in results), 3),
        "mean_lines": round(statistics.mean(r["lines"] for r in results), 3),
        "mean_pieces": round(statistics.mean(r["pieces"] for r in results), 3),
        "mean_steps": round(statistics.mean(r["steps"] for r in results), 3),
        "mean_reward": round(statistics.mean(r["total_reward"] for r in results), 3),
        "terminated_count": sum(r["terminated"] for r in results),
        "truncated_count": sum(r["truncated"] for r in results),
    }
    return results, summary


def export_results(out: str | Path, results: list[dict[str, Any]], summary: dict[str, Any]) -> tuple[Path, Path]:
    """Do not overwrite existing records. Only write upon explicit --out."""
    directory = Path(out)
    csv_path = directory / "episodes.csv"
    json_path = directory / "summary.json"
    if csv_path.exists() or json_path.exists():
        raise FileExistsError(f"Result already exists in {directory}; choose a new --out directory")
    directory.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(results)
    with json_path.open("x", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return csv_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Tetris Stage 2 Random Agent baseline (headless)")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--frame-dt", type=float, default=0.1)
    parser.add_argument("--out", type=Path, default=None, help="Optional output dir (never overwrite)")
    args = parser.parse_args()
    results, summary = run_random_baseline(
        episodes=args.episodes, seed=args.seed, max_steps=args.max_steps,
        frame_dt=args.frame_dt,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out is not None:
        csv_path, json_path = export_results(args.out, results, summary)
        print(f"CSV: {csv_path}\nSummary: {json_path}")


if __name__ == "__main__":
    main()
