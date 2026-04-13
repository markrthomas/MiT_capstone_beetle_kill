
import os
import torch
import torchvision
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader

# Define the dataset
class MyDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform

    def __len__(self):
        list = os.listdir(self.root)
        print("LIST:", list)
        return list

    def __getitem__(self, idx):
        img_path = os.path.join(self.root, str(idx) + '.jpg')
        print("PATH:")
        print(img_path)
        img = Image.open(img_path).convert('RGB')
        print("Name:", img)
        if self.transform is not None:
            img = self.transform(img)
        return img

# Create the dataloader
dataloader = DataLoader(MyDataset(root='./data/test'), batch_size=32, shuffle=True)

# Convert the images to tensors
for img in dataloader:
    img_tensor = torch.tensor(img)

"""
# Load the dataset
dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True)

# Create a data loader
data_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True, transform=transforms.ToTensor())
# train_data = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor())

# Iterate over the data loader
for i, (images, labels) in enumerate(data_loader):
  # Do something with the images and labels
  print(images.shape)
  print(labels.shape)
"""
