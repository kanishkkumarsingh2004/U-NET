import torch
import matplotlib.pyplot as plt
import os

# Set device
if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.cuda.set_device(0)
else:
    device = torch.device("cpu")
    print("CUDA is not available. Using CPU instead.")

# Check if model exists in model directory
model_path = 'models/Umodel.pth'
if os.path.exists(model_path):
    from model import UNet
    model = UNet(n_class=3).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
else:
    from model import u_model
    model = u_model

a = 572
from PIL import Image
import torchvision.transforms as transforms

# Load and preprocess the image
image = Image.open('A.png').convert('RGB') # A.png will be the input image for testing
transform = transforms.Compose([
    transforms.Resize((a, a)),
    transforms.ToTensor()
])
x = transform(image).unsqueeze(0).to(device)


output = model(x)
print(output.shape)

# Convert tensors to numpy arrays and squeeze batch dimension
x_np = x.squeeze(0).cpu().permute(1, 2, 0).numpy()
output_np = output.squeeze(0).cpu().detach().permute(1, 2, 0).numpy()

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# Plot input image
ax1.imshow(x_np)
ax1.set_title('Input Image')
ax1.axis('off')

# Plot output (3 channels)
ax2.imshow(output_np)
ax2.set_title('Model Output')
ax2.axis('off')

# Save the figure
plt.savefig('input_output_comparison.png')
plt.close()