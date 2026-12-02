import torch
import timm
import torch.nn as nn
import numpy as np

# Load original watermarked model
model1 = timm.create_model('efficientnet_b0', pretrained=False)
model1.classifier = nn.Linear(model1.classifier.in_features, 10)
state1 = torch.load("efficientnetB0_watermarked_optimal.pth", map_location="cpu")
model1.load_state_dict(state1)

# Load test model
model2 = timm.create_model('efficientnet_b0', pretrained=False)
model2.classifier = nn.Linear(model2.classifier.in_features, 10)
state2 = torch.load("test_model.pth", map_location="cpu")
model2.load_state_dict(state2)

# Extract classifier weights
w1 = state1["classifier.weight"].cpu().numpy().flatten()
w2 = state2["classifier.weight"].cpu().numpy().flatten()

# Compute correlation
num = np.sum(w1 * w2)
den = np.sqrt(np.sum(w1**2) * np.sum(w2**2))
corr = num / den

print("Watermark Correlation:", corr)

# Decision
if corr >= 0.7:
    print("Status: MODEL VALID")
else:
    print("Status: MODEL TAMPERED")