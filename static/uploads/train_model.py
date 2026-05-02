import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input

base_path = 'data/chest_xray' 
train_datagen = ImageDataGenerator(rescale=1./255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True)
test_datagen = ImageDataGenerator(rescale=1./255)

train_set = train_datagen.flow_from_directory(os.path.join(base_path, 'train'), target_size=(150, 150), batch_size=32, class_mode='binary')
test_set = test_datagen.flow_from_directory(os.path.join(base_path, 'test'), target_size=(150, 150), batch_size=32, class_mode='binary')

model = Sequential([
    Input(shape=(150, 150, 3)),
    Conv2D(32, (3,3), activation='relu'), MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'), MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'), MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'), Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(train_set, epochs=5, validation_data=test_set)
model.save('pneumonia_model.h5')
print("SUCCESS: CNN Model Trained!")