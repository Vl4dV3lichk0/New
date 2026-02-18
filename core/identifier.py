from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np

from .embeddings import EmbeddingExtractor
from .database import SpeakerDatabase


@dataclass
class IdentificationResult:
    status: str
    score: float | None = None
    id: str | None = None
    name: str | None = None
    best_guess: str | None = None
    msg: str | None = None


class SpeakerIdentifier:
    """High-level API for speaker identification based on embeddings and SQLite DB."""

    def __init__(self, db_path: str = "voiceprint.db") -> None:
        self.extractor = EmbeddingExtractor()
        self.db = SpeakerDatabase(db_path)
        self.profiles: List[Dict[str, Any]] = self.db.get_all_profiles()

        self.SIM_THRESHOLD_MATCH = 0.5
        self.SIM_THRESHOLD_NEW = 0.3

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def identify(self, audio_chunk: np.ndarray) -> IdentificationResult:
        """Identify speaker from raw mono 16kHz audio."""
        try:
            emb = self.extractor.encode(audio_chunk)
        except Exception as exc:  # noqa: BLE001
            return IdentificationResult(status="error", msg=str(exc))

        best_score = -1.0
        best_profile: Dict[str, Any] | None = None

        for profile in self.profiles:
            score = self._cosine_similarity(emb, profile["embedding"])
            if score > best_score:
                best_score = score
                best_profile = profile

        if best_profile and best_score > self.SIM_THRESHOLD_MATCH:
            self.db.update_profile_stats(best_profile["id"])
            return IdentificationResult(
                status="known",
                id=best_profile["id"],
                name=best_profile["name"],
                score=best_score,
            )

        if best_score < self.SIM_THRESHOLD_NEW:
            name = f"Unknown {len(self.profiles) + 1}"
            uid, name = self.db.add_profile(name, emb)
            self.profiles = self.db.get_all_profiles()
            return IdentificationResult(
                status="new",
                id=uid,
                name=name,
                score=best_score,
            )

        return IdentificationResult(
            status="uncertain",
            best_guess=best_profile["name"] if best_profile else None,
            score=best_score,
        )

