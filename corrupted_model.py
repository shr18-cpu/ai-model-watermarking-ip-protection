# corrupt_model.py
import torch

# Load original correct model file as raw bytes
with open("efficientnetB0_watermarked_optimal.pth", "rb") as f:
    data = f.read()

# Remove last 50% of bytes to corrupt it
cut = len(data) // 2
corrupted_data = data[:cut]

# Save corrupted file
with open("corrupted_model.pth", "wb") as f:
    f.write(corrupted_data)

print("corrupted_model.pth created successfully!")