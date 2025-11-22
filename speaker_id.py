import os
import sys
import sqlite3
import uuid
import numpy as np
import torch
import datetime

# CRITICAL FIX for Windows [WinError 1314]
# Disable symlinks completely - forces copy instead
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS'] = '1'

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
        # CRITICAL FIX for Windows [WinError 1314]
        # Disable symlinks completely - forces copy instead
        import os
        os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
        os.environ['HF_HUB_DISABLE_SYMLINKS'] = '1'  # Force copy instead of symlink
        
        # Use local directory to avoid cache issues
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "pretrained_models", "spkrec-ecapa-voxceleb")

        self.verification = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=model_dir,
            run_opts={"device": "cpu"}  # Force CPU for prototype compatibility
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
        # Ensure db_path is absolute
        if not os.path.isabs(db_path):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            db_path = os.path.join(base_dir, db_path)
            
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

    def rename_profile(self, uid, new_name):
        """Rename a speaker profile"""
        cursor = self.conn.cursor()
        cursor.execute("UPDATE speakers SET name = ? WHERE id = ?", (new_name, uid))
        self.conn.commit()
        return True

    def merge_profiles(self, source_uid, target_uid):
        """
        Merge source profile into target profile.
        Averages embeddings and combines sample counts.
        Deletes source profile.
        """
        cursor = self.conn.cursor()
        
        # Get both profiles
        cursor.execute("SELECT embedding, sample_count FROM speakers WHERE id = ?", (source_uid,))
        source_row = cursor.fetchone()
        if not source_row:
            return False
            
        cursor.execute("SELECT embedding, sample_count FROM speakers WHERE id = ?", (target_uid,))
        target_row = cursor.fetchone()
        if not target_row:
            return False
        
        source_emb = np.frombuffer(source_row[0], dtype=np.float32)
        source_count = source_row[1]
        target_emb = np.frombuffer(target_row[0], dtype=np.float32)
        target_count = target_row[1]
        
        # Weighted average of embeddings
        total_count = source_count + target_count
        merged_emb = (source_emb * source_count + target_emb * target_count) / total_count
        
        # Update target profile
        now = datetime.datetime.now().isoformat()
        cursor.execute("UPDATE speakers SET embedding = ?, sample_count = ?, last_seen = ? WHERE id = ?",
                      (merged_emb.tobytes(), total_count, now, target_uid))
        
        # Delete source profile
        cursor.execute("DELETE FROM speakers WHERE id = ?", (source_uid,))
        
        self.conn.commit()
        return True

    def delete_profile(self, uid):
        """Delete a speaker profile"""
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM speakers WHERE id = ?", (uid,))
        self.conn.commit()
        return True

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
