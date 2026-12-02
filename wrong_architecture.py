import torch
import torchvision.models as models

# Create a ResNet model instead of EfficientNet
wrong_model = models.resnet18(pretrained=False)
wrong_model.fc = torch.nn.Linear(wrong_model.fc.in_features, 10)

# Save as .pth
torch.save(wrong_model.state_dict(), "wrong_architecture.pth")
print("wrong_architecture_model.pth created successfully!")