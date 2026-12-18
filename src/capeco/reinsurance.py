"""Programme de réassurance catastrophe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Programme:
    """Excédent de sinistre tempête et grêle, régime des catastrophes naturelles."""

    storm_retention: float
    storm_limit: float
    natcat_cession: float
    natcat_stop_loss: float
    large_loss_retention: float

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> Programme:
        return cls(**{name: options[name] for name in cls.__dataclass_fields__})

    def storm(self, gross: np.ndarray) -> np.ndarray:
        """Perte nette d'un événement tempête ou grêle."""
        return gross - np.clip(gross - self.storm_retention, 0, self.storm_limit)

    def natcat(self, annual: np.ndarray) -> np.ndarray:
        """Perte nette annuelle des périls du régime : inondation, séisme, sécheresse."""
        return np.minimum((1 - self.natcat_cession) * annual, self.natcat_stop_loss)

    def large(self, claims: int, size: float) -> float:
        """Perte nette de plusieurs grands sinistres de même montant."""
        return claims * min(size, self.large_loss_retention)
