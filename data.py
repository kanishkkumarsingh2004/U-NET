import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

class CamVidDataset(Dataset):
    def __init__(self, input_dir, target_dir, transform=None):
        self.input_dir = input_dir
        self.target_dir = target_dir
        self.transform = transform
        self.input_images = sorted(os.listdir(input_dir))
        self.target_images = sorted(os.listdir(target_dir))

    def __len__(self):
        return len(self.input_images)

    def __getitem__(self, idx):
        input_path = os.path.join(self.input_dir, self.input_images[idx])
        target_path = os.path.join(self.target_dir, self.target_images[idx])
        
        input_image = Image.open(input_path).convert("RGB")
        target_image = Image.open(target_path).convert("RGB")
        
        if self.transform:
            input_image = self.transform(input_image)
            target_image = self.transform(target_image)
            
        return input_image, target_image

# Define paths
test_input_path = './data/a8/CamVid/test'
test_target_path = './data/a8/CamVid/test_labels'

train_input_path = './data/a8/CamVid/train'
train_target_path = './data/a8/CamVid/train_labels'


val_input_path = './data/a8/CamVid/val'
val_target_path = './data/a8/CamVid/val_labels'

# Define transformations
transform = transforms.Compose([
    transforms.Resize((572, 572)),
    transforms.ToTensor()
])

# Create datasets
test_dataset = CamVidDataset(test_input_path, test_target_path, transform=transform)
train_dataset = CamVidDataset(train_input_path, train_target_path, transform=transform)
val_dataset = CamVidDataset(val_input_path, val_target_path, transform=transform)


# Combine datasets
combined_dataset = torch.utils.data.ConcatDataset([train_dataset, test_dataset])
combined = torch.utils.data.ConcatDataset([combined_dataset, val_dataset])


# Create dataloader
batch_size = 4
dataloader = DataLoader(combined, batch_size=batch_size, shuffle=True)
