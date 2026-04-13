
import os
import torch
import numpy as np
import torchvision
from PIL import Image
from torchvision import transforms
from torchvision import models as models

'''
trans = transforms.Compose([transforms.ToTensor()])

# image = torchvision.io.read_image("./data/test_tree_vert.jpg")
image = "./data/test_tree_vert.jpg"
img = Image.open(image)
# print(image)

# resized_image = transforms.Resize((224, 224), antialias=None)(image)
# print(resized_image)

my_ten = trans(img)

print(my_ten)
'''

image_path = "./data/Data_Set_Spruce_Bark_Beetle/oblique/Backsjon_20201016_oblique/Images/"

# Load the images
images = []
file_list = os.listdir(image_path)
for file in file_list[:1]:
    img = Image.open(image_path+file)
    # img.thumbnail((256,256))
    # img.show()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

img = transform(img)
img = img.unsqueeze(0)

# img_tensor = torch.from_numpy(np.array(img))
# img_tensor = torch.from_numpy(np.array(img))
# transform = transforms.ToTensor()
# img_tensor = transform(img)

# Load the model
model = torchvision.models.vgg16()
print(model)

# reshape the tensor
# tensr = torch.reshape(img_tensor, (512,))

# reshape the tensor to match the size needed for vgg16
# tensr = torchvision.transforms.Resize(input_size)(img_tensor)

# Make a prediction
# prediction = model(tensr)
prediction = model(img)


# Prepare the training data.
# train_data = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor())
train_data = img

# Define the loss function and optimizer.
loss_function = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters())

# Train the model.
for epoch in range(10):
    for batch in train_data:
        print(batch)
        print(batch.size())
        inputs, labels = batch
        predictions = model(inputs)
        loss = loss_function(predictions, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Evaluate the model.
test_data = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.ToTensor())
correct = 0
total = 0
for batch in test_data:
    inputs, labels = batch
    predictions = model(inputs)
    _, predicted = torch.max(predictions.data, 1)
    total += labels.size(0)
    correct += (predicted == labels).sum().item()

print('Accuracy: {}'.format(correct / total))


"""
# too many images here for my machine ..
for image in os.listdir(image_path):
  image = Image.open(os.path.join(image_path, image))
  image = transforms.ToTensor()(image)
  images.append(image)

# Convert the images to tensors
images = torch.stack(images)

print(images.size())
exit



class ZipDataset(Dataset):

    def __init__(self, zip_file, transform=None):
        self.zip_file = zip_file
        self.transform = transform

    def __len__(self):
        return len(self.zip_file.namelist())

    def __getitem__(self, index):
        with zipfile.ZipFile(self.zip_file) as zip_file:
            file_name = zip_file.namelist()[index]
            file_path = os.path.join(self.zip_file.namelist(), file_name)
            data = torch.load(file_path)
            if self.transform is not None:
                data = self.transform(data)
        return data



# Load the image
#images = ImageFolder(root=image_path).load_sample()
images = ImageFolder(root=image_path)
# Load the images
#images = [Image.open(image_path) for image_path in image_paths]
# images = Image.open(image_path)

# Convert the images to tensors
transform = transforms.ToTensor()
images = [transform(image) for image in images]

# Check the shapes of the tensors
print(images[0].shape)
print(images[1].shape)
print(images[2].shape)

# Convert the image to a tensor
image = ToTensor()(image)

# Normalize the image
image = Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])(image)

# Create an annotator
annotator = ImageAnnotator(image)

# Add a bounding box
annotator.add_bounding_box(image, [100, 100, 200, 200])

# Save the annotations
annotator.save("annotations.json")

"""

