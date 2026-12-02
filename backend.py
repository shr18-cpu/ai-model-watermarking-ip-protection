from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
import os
import pickle
from werkzeug.utils import secure_filename

# Crypto
from cryptography.hazmat.primitives import hashes, hmac
from cryptography.hazmat.backends import default_backend
from cryptography.fernet import Fernet

# ----------------- Config -----------------
UPLOAD_FOLDER = "temp"
ALLOWED_EXTENSIONS = {"pth"}
SECRET_KEY = b"My_Super_Secret_Owner_Key_123"

CERTIFICATE_FILE = "ownership_certificate.pkl"
KEY_FILE = "secret.key"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = Flask(__name__)
CORS(app)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# ----------------- Load Model -----------------
model = timm.create_model("efficientnet_b0", pretrained=False)
model.classifier = nn.Linear(model.classifier.in_features, 10)
try:
    state_dict = torch.load("efficientnetB0_watermarked_optimal.pth", map_location=device)
    model.load_state_dict(state_dict)
except RuntimeError:
    raise RuntimeError(
        "Server model loading failed: Architecture mismatch or corrupted model file."
    )
model.eval().to(device)

# Load watermark
watermark = torch.from_numpy(np.load("watermark.npy")).float().to(device)

# ----------------- Helper Functions -----------------

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# 🔹 Watermark Detection
def detect_watermark(model, watermark):
    with torch.no_grad():
        w = model.classifier.weight
        corr = F.cosine_similarity(w.flatten(), watermark.flatten(), dim=0)
    return corr.item()


# 🔹 Authentication
def authenticate_model(model, watermark, threshold=0.6):
    corr = detect_watermark(model, watermark)
    return corr >= threshold, corr


# 🔹 Hash
def generate_watermark_hash(watermark):
    digest = hashes.Hash(hashes.SHA256(), backend=default_backend())
    digest.update(watermark.cpu().numpy().tobytes())
    return digest.finalize()


# 🔹 Decrypt + Verify Certificate
def verify_ownership_certificate(watermark, cert_file=CERTIFICATE_FILE):
    try:
        # Load secret key
        with open(KEY_FILE, "rb") as kf:
            key = kf.read()

        cipher = Fernet(key)

        # Load encrypted certificate
        with open(cert_file, "rb") as f:
            encrypted_data = f.read()

        #  Decrypt
        decrypted_data = cipher.decrypt(encrypted_data)

        # Deserialize
        certificate = pickle.loads(decrypted_data)

        # Recreate hash
        watermark_hash = generate_watermark_hash(watermark)

        # Verify signature
        h = hmac.HMAC(SECRET_KEY, hashes.SHA256(), backend=default_backend())
        h.update(watermark_hash)
        h.verify(certificate["signature"])

        return True

    except Exception as e:
        print("Verification error:", str(e))
        return False


# ----------------- Routes -----------------

@app.route("/")
def home():
    return "Backend with Encryption-Decryption is running"


@app.route("/upload_model", methods=["POST"])
def upload_model():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        # Load user model
        user_model = timm.create_model("efficientnet_b0", pretrained=False)
        user_model.classifier = nn.Linear(user_model.classifier.in_features, 10)
        try:
            state_dict = torch.load(filepath, map_location=device)
            user_model.load_state_dict(state_dict)
        except RuntimeError:
            return jsonify({
        "authenticated": False,
        "ownership_valid": False,
        "error": "Model loading failed: Architecture mismatch"
    }), 400
        user_model.eval().to(device)

        # Step 1: Watermark Authentication
        auth_status, corr = authenticate_model(user_model, watermark)

        # Step 2: Ownership Verification (ONLY if authenticated)
        ownership_valid = False
        if auth_status:
            ownership_valid = verify_ownership_certificate(watermark)

        return jsonify({
            "authenticated": auth_status,
            "watermark_correlation": float(corr),
            "ownership_valid": ownership_valid
        })

    except Exception as e:
        return jsonify({
            "authenticated": False,
            "ownership_valid": False,
            "error": str(e)
        }), 500


# ----------------- Main -----------------
if __name__ == "__main__":
    app.run(debug=True)