import io
import os
from typing import List

import numpy as np
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from core.identifier import SpeakerIdentifier
from core.database import SpeakerDatabase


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
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio.astype(np.float32)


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
    return JSONResponse(content=result.__dict__)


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
            results.append({"file": f.filename, **res.__dict__})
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

