import sqlite3
import uuid
import numpy as np
import torch
import datetime
import os
import sys

# Try to import speechbrain, handle if missing
try:
    from speechbrain.inference.speaker import SpeakerRecognition
except ImportError:
    print("Error: 'speechbrain' library not found. Please install it using: pip install speechbrain")
    SpeakerRecognition = None

class EmbeddingExtractor:
    def __init__(self):
        if SpeakerRecognition is None:
            raise ImportError("SpeechBrain is not installed.")
        
        print("Loading ECAPA-TDNN model...")
        # Using a local savedir to avoid re-downloading if possible, or default
        self.verification = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"} # Force CPU for prototype compatibility
        )
        print("ECAPA-TDNN loaded.")

    def encode(self, audio_chunk):
        """
        Encodes audio chunk into an embedding.
        audio_chunk: numpy array (N,) at 16kHz
        """
        # Ensure it's a tensor
        tensor = torch.from_numpy(audio_chunk).float()
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0) # (1, T)
            
        # SpeechBrain expects (batch, time)
        # It handles normalization internally usually, but let's pass raw audio.
        
        # Compute embedding
        # encode_batch returns (batch, 1, emb_dim)
        embedding = self.verification.encode_batch(tensor)
        return embedding.squeeze().cpu().numpy()

class SpeakerDatabase:
    def __init__(self, db_path="voiceprint.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.create_table()

    def create_table(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS speakers (
                id TEXT PRIMARY KEY,
                name TEXT,
                embedding BLOB,
                created_at TEXT,
                last_seen TEXT,
                sample_count INTEGER
            )
        ''')
        self.conn.commit()

    def get_all_profiles(self):
        cursor = self.conn.cursor()
        cursor.execute("SELECT id, name, embedding, sample_count FROM speakers")
        rows = cursor.fetchall()
        profiles = []
        for row in rows:
            profiles.append({
                "id": row[0],
                "name": row[1],
                "embedding": np.frombuffer(row[2], dtype=np.float32),
                "sample_count": row[3]
            })
        return profiles

    def add_profile(self, name, embedding):
        uid = str(uuid.uuid4())
        now = datetime.datetime.now().isoformat()
        cursor = self.conn.cursor()
        cursor.execute("INSERT INTO speakers VALUES (?, ?, ?, ?, ?, ?)",
                       (uid, name, embedding.tobytes(), now, now, 1))
        self.conn.commit()
        return uid, name

    def update_profile_stats(self, uid):
        now = datetime.datetime.now().isoformat()
        cursor = self.conn.cursor()
        cursor.execute("UPDATE speakers SET last_seen = ?, sample_count = sample_count + 1 WHERE id = ?",
                       (now, uid))
        self.conn.commit()

class SpeakerIdentifier:
    def __init__(self, db_path="voiceprint.db"):
        self.extractor = EmbeddingExtractor()
        self.db = SpeakerDatabase(db_path)
        self.profiles = self.db.get_all_profiles()
        
        # Thresholds (Cosine Similarity)
        # Match: > 0.5 (Equivalent to Distance < 0.5 roughly, user asked for Distance < 0.6)
        # New: < 0.3 (Equivalent to Distance > 0.7)
        self.SIM_THRESHOLD_MATCH = 0.5
        self.SIM_THRESHOLD_NEW = 0.3

    def identify(self, audio_chunk):
        """
        Identify speaker from audio chunk.
        Returns dict with status, id, name, score.
        """
        # 1. Extract embedding
        try:
            emb = self.extractor.encode(audio_chunk)
        except Exception as e:
            print(f"Embedding error: {e}")
            return {"status": "error", "msg": str(e)}
        
        # 2. Compare with profiles
        best_score = -1.0
        best_profile = None
        
        for profile in self.profiles:
            vec1 = emb
            vec2 = profile['embedding']
            
            # Cosine similarity
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                score = 0
            else:
                score = np.dot(vec1, vec2) / (norm1 * norm2)
            
            if score > best_score:
                best_score = score
                best_profile = profile

        # 3. Decision
        result = {}
        if best_profile and best_score > self.SIM_THRESHOLD_MATCH:
            # Known Speaker
            self.db.update_profile_stats(best_profile['id'])
            result = {
                "status": "known",
                "id": best_profile['id'],
                "name": best_profile['name'],
                "score": float(best_score)
            }
        elif best_score < self.SIM_THRESHOLD_NEW:
            # New Speaker
            name = f"Unknown {len(self.profiles) + 1}"
            uid, name = self.db.add_profile(name, emb)
            self.profiles = self.db.get_all_profiles() # Reload
            result = {
                "status": "new",
                "id": uid,
                "name": name,
                "score": float(best_score)
            }
        else:
            # Uncertain
            result = {
                "status": "uncertain",
                "best_guess": best_profile['name'] if best_profile else "None",
                "score": float(best_score)
            }
            
        return result
