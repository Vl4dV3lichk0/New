import base64
import io
from typing import List

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from core.identifier import SpeakerIdentifier


app = FastAPI(title="VoicePrint ID API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_audio_bytes_to_mono_16k(data: bytes) -> np.ndarray:
    """Decode audio bytes to mono 16kHz float32 numpy array."""
    with io.BytesIO(data) as buf:
        audio, sr = sf.read(buf, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    # resample if needed
    target_sr = 16000
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio.astype(np.float32)


def _build_visualizations(audio: np.ndarray, sr: int = 16000) -> dict:
    """Prepare lightweight waveform data and spectrogram PNG (base64)."""
    # waveform (downsampled for drawing)
    max_points = 800
    if len(audio) > max_points:
        step = len(audio) // max_points
        wf_samples = audio[::step][:max_points]
    else:
        wf_samples = audio

    # spectrogram image
    try:
        spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_fft=512, hop_length=256, n_mels=64
        )
        spec_db = librosa.power_to_db(spec, ref=np.max)

        fig, ax = plt.subplots(figsize=(3.6, 2.0), dpi=120)
        ax.axis("off")
        librosa.display.specshow(  # type: ignore[attr-defined]
            spec_db,
            sr=sr,
            hop_length=256,
            x_axis=None,
            y_axis=None,
            cmap="magma",
        )
        buf = io.BytesIO()
        plt.tight_layout(pad=0)
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("ascii")
        spec_image = f"data:image/png;base64,{b64}"
    except Exception:
        spec_image = None

    return {
        "waveform": {
            "samples": wf_samples.tolist(),
            "sample_rate": sr,
        },
        "spectrogram": {
            "image": spec_image,
        },
    }


_identifier = SpeakerIdentifier(db_path="voiceprint.db")


@app.post("/api/identify/file")
async def identify_file(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    raw = await file.read()
    try:
        audio = _load_audio_bytes_to_mono_16k(raw)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Cannot read audio: {exc}") from exc

    result = _identifier.identify(audio)
    vis = _build_visualizations(audio)
    payload = {**result.__dict__, **vis}
    return JSONResponse(content=payload)


@app.get("/api/profiles")
async def list_profiles():
    db = _identifier.db
    profiles = db.get_all_profiles()
    return {"profiles": [
        {
            "id": p["id"],
            "name": p["name"],
            "sample_count": p["sample_count"],
        }
        for p in profiles
    ]}


@app.put("/api/profiles/{profile_id}")
async def rename_profile(profile_id: str, new_name: str):
    ok = _identifier.db.rename_profile(profile_id, new_name)
    if not ok:
        raise HTTPException(status_code=404, detail="Profile not found")
    # keep in-memory cache in sync
    _identifier.profiles = _identifier.db.get_all_profiles()
    return {"status": "ok"}


@app.delete("/api/profiles/{profile_id}")
async def delete_profile(profile_id: str):
    ok = _identifier.db.delete_profile(profile_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Profile not found")
    _identifier.profiles = _identifier.db.get_all_profiles()
    return {"status": "ok"}


@app.post("/api/profiles/merge")
async def merge_profiles(source_id: str, target_id: str):
    ok = _identifier.db.merge_profiles(source_id, target_id)
    if not ok:
        raise HTTPException(status_code=400, detail="Cannot merge profiles")
    _identifier.profiles = _identifier.db.get_all_profiles()
    return {"status": "ok"}


@app.post("/api/identify/batch")
async def identify_batch(files: List[UploadFile] = File(...)):
    results = []
    for f in files:
        raw = await f.read()
        try:
            audio = _load_audio_bytes_to_mono_16k(raw)
            res = _identifier.identify(audio)
            vis = _build_visualizations(audio)
            results.append({"file": f.filename, **res.__dict__, **vis})
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "file": f.filename,
                    "status": "error",
                    "msg": str(exc),
                }
            )
    return {"results": results}


@app.get("/health")
async def health():
    return {"status": "ok"}


# Serve static web UI from /web (optional, for convenience)
app.mount(
    "/web",
    StaticFiles(directory="web", html=True),
    name="web",
)


@app.get("/", include_in_schema=False)
async def root():
    """Redirect bare / to web UI."""
    return RedirectResponse(url="/web/")



