# Project Overview

This project implements a semantic segmentation pipeline using a U-Net architecture in PyTorch. The code is organized into four main files: `model.py`, `data.py`, `train.py`, and `test.py`. Below is a description of each file and how they work together.

---

## 1. `model.py` - U-Net Model Definition

- **Purpose:** Defines the U-Net neural network architecture for image segmentation.
- **Key Components:**
  - **UNet class:** Inherits from `nn.Module`. Implements the encoder-decoder structure of U-Net, with skip connections between corresponding encoder and decoder layers.
    - **Encoder:** Series of convolutional and max-pooling layers to extract features and reduce spatial dimensions.
    - **Decoder:** Uses transposed convolutions (up-convolutions) to upsample feature maps and concatenate with encoder outputs (skip connections).
    - **Output Layer:** Final convolution to produce the segmentation map with the desired number of classes.
  - **u_model:** An instance of the UNet model with 3 output classes, moved to the appropriate device (CPU or GPU).
  - **Device Selection:** Automatically selects CUDA if available, otherwise uses CPU.

---

## 2. `data.py` - Data Loading and Preprocessing

- **Purpose:** Handles loading and preprocessing of the CamVid dataset for training, validation, and testing.
- **Key Components:**
  - **CamVidDataset class:** Custom PyTorch `Dataset` for loading paired input and target images from specified directories.
    - Loads images, applies transformations (resize and convert to tensor), and returns input-target pairs.
  - **Dataset Paths:** Specifies directories for training, validation, and test images and their corresponding labels.
  - **Transformations:** All images are resized to 572x572 and converted to tensors.
  - **Dataset Creation:** Instantiates datasets for train, validation, and test splits.
  - **Dataset Combination:** Combines all datasets into a single dataset using `ConcatDataset`.
  - **DataLoader:** Creates a PyTorch `DataLoader` for batching and shuffling the combined dataset.

---

## 3. `train.py` - Model Training

- **Purpose:** Trains the U-Net model on the dataset.
- **Key Components:**
  - **Model Loading:** Loads a saved model checkpoint if available; otherwise, initializes a new model.
  - **Loss Function:** Uses Mean Squared Error (MSE) loss for training.
  - **Optimizer:** Uses Adam optimizer with a very small learning rate.
  - **Training Loop:** For each epoch and batch:
    - Moves data to the selected device.
    - Performs forward and backward passes.
    - Updates model parameters.
    - Prints loss statistics.
    - Saves the model checkpoint after each batch.
  - **Epochs:** Trains for 100 epochs.

---

## 4. `test.py` - Model Inference and Visualization

- **Purpose:** Loads a trained model and visualizes its predictions on a sample image.
- **Key Components:**
  - **Model Loading:** Loads the trained model from checkpoint if available; otherwise, uses the default model.
  - **Image Preprocessing:** Loads and resizes a sample image (`A.png`), converts it to a tensor, and adds a batch dimension.
  - **Inference:** Passes the image through the model to get the output segmentation map.
  - **Visualization:** Uses Matplotlib to display the input image and the model's output side by side.
  - **Saving Results:** Saves the comparison figure as `input_output_comparison.png`.

---

## How It All Works Together

1. **Data Preparation:** `data.py` prepares the dataset and dataloader for training and evaluation.
2. **Model Definition:** `model.py` defines the U-Net architecture used for segmentation.
3. **Training:** `train.py` trains the U-Net model using the data provided by `data.py`, saving checkpoints during training.
4. **Testing/Visualization:** `test.py` loads the trained model and visualizes its predictions on a sample image.

This modular structure allows for easy modification and extension of the model, data pipeline, and training process.
