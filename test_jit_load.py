import torch
import os

path = r"c:\Users\vladv\OneDrive\Desktop\Рабочие моменты\диссертация\наработки\New\pretrained_models\torch_hub\snakers4_silero-vad_master\src\silero_vad\data\silero_vad.jit"

print(f"Path exists: {os.path.exists(path)}")

try:
    print("Attempting to load with path string...")
    model = torch.jit.load(path)
    print("Success with path string!")
except Exception as e:
    print(f"Failed with path string: {e}")

try:
    print("Attempting to load with file object...")
    with open(path, 'rb') as f:
        model = torch.jit.load(f)
    print("Success with file object!")
except Exception as e:
    print(f"Failed with file object: {e}")
