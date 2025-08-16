from model import u_model, device
from data import dataloader
import torch
import torch.optim as optim
import torch.nn as nn
import os
# Hyperparameters
epochs = 100
learning_rate = 0.000000001

# Initialize model, loss function and optimizer
model_path = 'models/Umodel.pth'
if os.path.exists(model_path):
    print("Loading model from checkpoint...")
    from model import UNet
    model = UNet(n_class=3).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
else:
    print("No model checkpoint found. Generating model from scratch...")
    model = u_model
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    
    for i, (inputs, targets) in enumerate(dataloader):
        # Move data to device
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        # Zero the parameter gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        # Print statistics
        running_loss += loss.item()
        print(f'Epoch [{epoch + 1}/{epochs}], Step [{i + 1}/{len(dataloader)}], Loss: {running_loss / 10:.4f}')
        running_loss = 0.0

        # Save model checkpoint
        torch.save(model.state_dict(), 'models/Umodel.pth')

print('Finished Training')