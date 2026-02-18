import os
from typing import Any

import numpy as np
import torch

# Some builds of torchaudio (e.g. CPU-only wheels) do not expose list_audio_backends,
# but SpeechBrain unconditionally calls it during import. Patch it to avoid crashes.
try:  # pragma: no cover - defensive patch
    import torchaudio  # type: ignore[attr-defined]

    if not hasattr(torchaudio, "list_audio_backends"):

        def _list_audio_backends() -> list[str]:
            return []

        torchaudio.list_audio_backends = _list_audio_backends  # type: ignore[attr-defined]
except Exception:
    torchaudio = None  # type: ignore[assignment]

try:
    from speechbrain.inference.speaker import SpeakerRecognition
except ImportError:
    SpeakerRecognition = None


class EmbeddingExtractor:
    """Wrapper around SpeechBrain ECAPA-TDNN to produce speaker embeddings."""

    def __init__(self, device: str = "cpu") -> None:
        if SpeakerRecognition is None:
            raise ImportError(
                "SpeechBrain is not installed. Install with: pip install speechbrain"
            )

        # Disable symlinks (Windows compatibility)
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(base_dir)
        model_dir = os.path.join(
            project_root, "pretrained_models", "spkrec-ecapa-voxceleb"
        )

        self.verification: Any = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=model_dir,
            run_opts={"device": device},
        )

    def encode(self, audio_chunk: np.ndarray) -> np.ndarray:
        """
        Encode mono 16kHz audio into an embedding.

        Args:
            audio_chunk: numpy array (N,) at 16kHz
        """
        tensor = torch.from_numpy(audio_chunk).float()
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)  # (1, T)

        embedding = self.verification.encode_batch(tensor)
        return embedding.squeeze().cpu().numpy()

