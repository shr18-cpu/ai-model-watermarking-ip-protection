import pickle

# Load the correct certificate
with open("ownership_certificate.pkl", "rb") as f:
    cert = pickle.load(f)

# Corrupt the signature
cert["signature"] = b"THIS_IS_AN_INVALID_SIGNATURE"

# Save wrong certificate
with open("wrong_ownership_certificate.pkl", "wb") as f:
    pickle.dump(cert, f)

print("wrong_ownership_certificate.pkl created successfully!")