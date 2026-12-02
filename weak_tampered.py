import torch
import timm
import torch.nn as nn

# -------- Load Original Watermarked Model --------
model = timm.create_model('efficientnet_b0', pretrained=False)
model.classifier = nn.Linear(model.classifier.in_features, 10)
state_dict = torch.load("efficientnetB0_watermarked_optimal.pth", map_location="cpu")
model.load_state_dict(state_dict)

# -------- Weak Tampering Process --------
# Add very small random noise to classifier weights only
tampered_state_dict = {}
for key, value in model.state_dict().items():
    if "classifier.weight" in key:
        # Small noise for weak tampering
        noise = 0.005 * torch.randn_like(value)   # Adjust 0.005 for weaker/stronger effect
        tampered_state_dict[key] = value + noise
    else:
        # Keep other weights intact
        tampered_state_dict[key] = value

# Save the weakly tampered model
torch.save(tampered_state_dict, "weak_tampered.pth")
print("weakly_tampered.pth created successfully!")