"""LeRobot plugin registration and public fixed-lag API."""

from .visual_lag import FixedVisualLagWrapper, HistoryEntry

# LeRobot discovers third-party environments by importing packages named
# ``lerobot_env_*``. Importing this module therefore performs the registration.
from .config import FixedLagLiberoEnvConfig

__all__ = ["FixedLagLiberoEnvConfig", "FixedVisualLagWrapper", "HistoryEntry"]
