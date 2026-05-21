import os
import shutil
import random

# Paths to your 'yes' and 'no' directories
yes_path = r'C:\Users\vaish\AI_Medical_Diagnosis\datasets\brain_tumor\brain_tumor_dataset\yes'
no_path = r'C:\Users\vaish\AI_Medical_Diagnosis\datasets\brain_tumor\brain_tumor_dataset\no'

# New directory structure for training and testing
train_tumor = r'C:\Users\vaish\AI_Medical_Diagnosis\datasets\brain_tumor\train\tumor'
train_normal = r'C:\Users\vaish\AI_Medical_Diagnosis\datasets\brain_tumor\train\normal'
test_tumor = r'C:\Users\vaish\AI_Medical_Diagnosis\datasets\brain_tumor\test\tumor'
test_normal = r'C:\Users\vaish\AI_Medical_Diagnosis\datasets\brain_tumor\test\normal'

# Create directories if they don't exist
os.makedirs(train_tumor, exist_ok=True)
os.makedirs(train_normal, exist_ok=True)
os.makedirs(test_tumor, exist_ok=True)
os.makedirs(test_normal, exist_ok=True)

# Get all files from the 'yes' and 'no' directories
yes_images = os.listdir(yes_path)
no_images = os.listdir(no_path)

# Shuffle the images (for randomness in training and testing splits)
random.shuffle(yes_images)
random.shuffle(no_images)

# Split images for training and testing (80% training, 20% testing)
train_size_yes = int(0.8 * len(yes_images))
train_size_no = int(0.8 * len(no_images))

# Move the images to the appropriate directories
for image in yes_images[:train_size_yes]:
    shutil.move(os.path.join(yes_path, image), os.path.join(train_tumor, image))

for image in no_images[:train_size_no]:
    shutil.move(os.path.join(no_path, image), os.path.join(train_normal, image))

for image in yes_images[train_size_yes:]:
    shutil.move(os.path.join(yes_path, image), os.path.join(test_tumor, image))

for image in no_images[train_size_no:]:
    shutil.move(os.path.join(no_path, image), os.path.join(test_normal, image))

print("Images have been successfully organized into train and test folders.")
