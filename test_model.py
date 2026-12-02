import torch
import torch.nn as nn
import timm

# Create a dummy EfficientNet-B0 model (same as backend expects)
model = timm.create_model('efficientnet_b0', pretrained=False)
model.classifier = nn.Linear(model.classifier.in_features, 10)

# Save only the state_dict
torch.save(model.state_dict(), "test_model.pth")

print("test_model.pth created successfully!")