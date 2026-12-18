# AI Tetris — Stage 5.9.5

Stage 5.9.5 is the current playable game and Training Lab. Launch with `python launcher.py` (Windows: use the project virtual environment or run the launcher setup flow). Game dependencies are in `requirements.txt`; DQN also needs `requirements-dqn.txt` and, on Windows, `requirements-dqn-windows.txt`.

## Optional DQN setup (Windows CPU default)

Run `python launcher.py --install-dqn --setup-only` and confirm the installation prompt. On Windows, new DQN installations use PyTorch **2.10.0+cpu** from the official PyTorch CPU index; other platforms retain the existing dependency range. This pin was selected after 2.15.0 and 2.15.0+cpu imports were blocked by Smart App Control on the development PC, while 2.10.0+cpu imported successfully. It is not a guarantee against future security-policy changes. Existing complete installations are not silently upgraded or downgraded. For a deliberate Windows installation or repair in the existing project environment, run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dqn.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dqn-windows.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.rand(2,3))"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Keep Windows security controls enabled. Do not download replacement DLLs. CUDA builds remain an explicit, separately configured option. Record actual runtime versions when comparing experiments; D8 used PyTorch 2.15.0 on CPU, so a D10 run under 2.10.0+cpu also changes the software runtime. Repeat the R3 baseline under the same runtime for a controlled reward-only comparison.

## Play

From the lobby, select **Single Player**, then **Human Player** or **AI Player**. AI Player lists completed, compatible Q-Learning and DQN models in `training_outputs`. Select one to play one game. The selected model is loaded for inference only: exploration is zero, model weights are never updated, and the game stops at game over. Press `P` to pause or resume, use the pause menu to restart, and press `-` / `+` during AI play to adjust speed. The leaderboard records qualifying AI scores under the model name; click an AI entry to inspect its algorithm, reward and saved training settings. **Two Players** remains human against human.

## Training Lab

Create a Q-Learning or DQN model, configure episodes and advanced hyperparameters, and train. The only Q policy uses legal-action masking for exploration, greedy actions and the next-state TD target. DQN uses the 453-feature board-v3 input and legal-action masking for selection and TD targets. Both use the R4 reward (R3 plus -6 on true top-out; no fixed lock bonus). The Lab retains model browsing, read-only replay, learning curves, Q-table inspection, import/export and warm-start continuation. Continuation creates a new run; it does not change the parent.

Only current models are shown for play or continuation. Incompatible old runs remain on disk but are rejected by import, loading or continuation. Current formats: Q encoder `tetris-tabular-v4` (13 fields), DQN encoder `tetris-dqn-board-v3` (453 inputs), reward `potential-line-clear-efficiency-terminal-v6`; model variants are `Q` or `DQN`. A ZIP must also pass its manifest checks. No historical reward or encoder conversion is performed.

## Data and tests

`data/`, `training_outputs/`, `training_imports/`, and `training_exports/` are user data directories and are not included in the source release. Keep them when updating a local installation. Training Lab imports create new run directories. Model archiving is recoverable. To test: `python -m unittest discover -s tests -q`. The Stage 5.9 integration test also performs a one-episode Q training run in a temporary directory and checks archive import, read-only AI inference and leaderboard recording. DQN requires PyTorch and NumPy for training/inference.

The source release is intended for Windows acceptance before any GitHub main merge. AI-versus-AI and human-versus-AI battles are deferred.

## R4 reward details

The task rewards line clears (10/30/50/80), charges -0.002 per step and -0.05 for invalid actions, and has no fixed lock bonus. Potential shaping is `gamma * Phi(next) - Phi(current)`, including non-locking transitions, with zero true-terminal potential and bootstrap-preserving truncation. The runtime metadata and model files record the reward version and gamma. See [Stage 5.9 design and audit](docs/decisions/2026-12-09_rl_stage59.md). R3 additionally charges -0.02 for horizontal/rotation actions that revisit one of the last five active-piece geometric poses since downward progress, and -0.004 for noop without downward progress or a lock. The risk bits are visible in Q and DQN observations, but are not a full history. See [Stage 5.9.2 design and audit](docs/decisions/2026-12-10_rl_stage592.md). Raw reward is not directly comparable to R1/R2; inspect lines, operation counts and discounted efficiency. R4 additionally charges -6 on true top-out, never on time-limit truncation. Training and evaluation CSVs expose reward_terminal and discounted_terminal. Train new R4 models; old R3/R2/R1 weights are incompatible. See [Stage 5.9.3 design](docs/decisions/2026-12-10_rl_stage593.md). No periodic evaluation has been added.

## Stage 5.9.1 long-run capacity

Training episodes in the GUI and backend: 1–10,000,000 per Q or DQN run. Training Lab has an editable **Steps per episode** field (1–100,000, default 100,000) shared by training and final evaluation. A true top-out still ends the episode immediately; reaching the step budget still truncates without the R4 top-out penalty. Blank Epsilon Decay still means ceil(70% of training episodes); explicit values are retained. Current R4 models remain compatible and their historical results keep their original step limits. New continuation configurations for pre-5.9.5 models default to 100,000 steps; later parents with an explicit Lab step budget retain it, editable before training. Standalone Q CLI keeps its historical 3,000-step default; pass --max-steps 100000 for the longer training budget.

Q-table: at most 1,000,000 distinct stored states (no silent eviction); Q JSON limit 256 MiB; per-CSV limit 256 MiB; ZIP compressed and aggregate uncompressed limits 600 MiB each. The 1,000 Lab evaluation-episode cap, DQN replay-buffer settings, model/archive/CSV byte limits, and eight primitive actions are unchanged. A 10,000,000-episode setting is an input ceiling, not a hardware or export guarantee: large runs may exceed RAM, disk or the unchanged archive/CSV import and analytics guards. Use disjoint evaluation seeds (e.g. 20,000,000 for training seed 42 and 10,000,000 episodes). Stopped/failed runs are not resumable; no checkpoint mechanism is added.

### Exploration schedule default

For new Q-Learning and DQN runs, leave Epsilon decay blank (displayed as `Auto: N`) to use 70% of the training episodes, rounded up to a whole episode. Enter a positive integer to override it; clearing that field restores automatic mode. Exported settings store the resolved integer, so old runs and explicit decay values remain reproducible. For continuation, the existing equal start/end epsilon is unchanged. The Q-Learning CLI also uses this default unless `--epsilon-decay-episodes` is supplied.
