"""Shared finite limits for long Training Lab runs and their exchange files."""
MIB = 1024 * 1024
MAX_TRAIN_EPISODES = 10_000_000
MAX_LAB_EPISODE_STEPS = 100_000
# A new Lab run uses the raised cap unless the user selects a smaller one.
DEFAULT_LAB_EPISODE_STEPS = MAX_LAB_EPISODE_STEPS
MAX_Q_STATES = 1_000_000
MAX_Q_MODEL_BYTES = 256 * MIB
MAX_TRAIN_CSV_BYTES = 256 * MIB
MAX_ARCHIVE_BYTES = 600 * MIB
MAX_TOTAL_UNPACKED = 600 * MIB


def default_epsilon_decay_episodes(episodes: int) -> int:
    """70% of the training budget, rounded up to a whole episode (minimum 1)."""
    if type(episodes) is not int or not 1 <= episodes <= MAX_TRAIN_EPISODES:
        raise ValueError(f'Training episodes must be 1..{MAX_TRAIN_EPISODES}')
    return max(1, (7 * episodes + 9) // 10)
