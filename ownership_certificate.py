import torch
import numpy as np
import pickle
from cryptography.hazmat.primitives import hashes, hmac
from cryptography.hazmat.backends import default_backend
from cryptography.fernet import Fernet

# ================= CONFIG =================
SECRET_KEY = b"My_Super_Secret_Owner_Key_123"
CERTIFICATE_FILE = "ownership_certificate.pkl"
KEY_FILE = "secret.key"

# ================= LOAD WATERMARK =================
watermark = torch.from_numpy(np.load("watermark.npy")).float()

# ================= GENERATE HASH =================
def generate_watermark_hash(watermark):
    digest = hashes.Hash(hashes.SHA256(), backend=default_backend())
    digest.update(watermark.numpy().tobytes())
    return digest.finalize()

# ================= GENERATE SIGNATURE =================
def generate_signature(watermark_hash):
    h = hmac.HMAC(SECRET_KEY, hashes.SHA256(), backend=default_backend())
    h.update(watermark_hash)
    return h.finalize()

# ================= CREATE CERTIFICATE =================
def create_ownership_certificate(watermark):
    # Step 1: Hash
    watermark_hash = generate_watermark_hash(watermark)

    # Step 2: Sign
    signature = generate_signature(watermark_hash)

    certificate = {
        "watermark_hash": watermark_hash,
        "signature": signature
    }

    # Step 3: Encrypt using Fernet
    key = Fernet.generate_key()
    cipher = Fernet(key)

    serialized_data = pickle.dumps(certificate)
    encrypted_data = cipher.encrypt(serialized_data)

    # Save encrypted certificate
    with open(CERTIFICATE_FILE, "wb") as f:
        f.write(encrypted_data)

    # Save key (VERY IMPORTANT)
    with open(KEY_FILE, "wb") as kf:
        kf.write(key)

    print("✅ Encrypted ownership_certificate.pkl created!")
    print("🔑 secret.key generated (keep it safe!)")

# ================= MAIN =================
if __name__ == "__main__":
    create_ownership_certificate(watermark)