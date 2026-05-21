from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam

# Set paths for the dataset
train_dir = 'C:/Users/vaish/AI_Medical_Diagnosis/datasets/chest_xray_pneumonia/chest_xray/train'
test_dir = 'C:/Users/vaish/AI_Medical_Diagnosis/datasets/chest_xray_pneumonia/chest_xray/test'

# Image data generators for training and testing
train_datagen = ImageDataGenerator(rescale=1./255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True)
test_datagen = ImageDataGenerator(rescale=1./255)

# Load the data from directories
train_data = train_datagen.flow_from_directory(
    train_dir, 
    target_size=(150, 150),  # Resize images to 150x150
    batch_size=32,           # Number of images per batch
    class_mode='binary'      # Binary classification (2 classes)
)

test_data = test_datagen.flow_from_directory(
    test_dir, 
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

# Create a CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')  # Binary classification (PNEUMONIA vs. NORMAL)
])

# Compile the model
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(train_data, epochs=10, validation_data=test_data)

# Save the model
model.save('pneumonia_model.h5')
