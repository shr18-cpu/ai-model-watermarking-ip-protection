import torch
import timm
import torch.nn as nn

# Load model
model = timm.create_model('efficientnet_b0', pretrained=False)
model.classifier = nn.Linear(model.classifier.in_features, 10)

state_dict = torch.load("efficientnetB0_watermarked_optimal.pth", map_location="cpu")
model.load_state_dict(state_dict)

tampered_state_dict = {}

for key, value in model.state_dict().items():
    if torch.is_floating_point(value):
        if "classifier.weight" in key:
            # Strong tampering for watermark layer
            noise = 0.5 * torch.randn_like(value)
            tampered_state_dict[key] = value + noise
        else:
            # Mild tampering elsewhere
            noise = 0.05 * torch.randn_like(value)
            tampered_state_dict[key] = value + noise
    else:
        tampered_state_dict[key] = value

torch.save(tampered_state_dict, "strong_tampered.pth")
print("Strongly tampered model saved as strong_tampered.pth")