
import streamlit as st
import os
import sys
import glob
from tqdm import tqdm
import cv2
import time
from PIL import Image
import numpy as np 
import pandas as pd
import shutil

import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import pandas as pd
import os 
import tensorflow as tf
import sys
print(tf.keras.__version__)
from PIL import * 
from keras import optimizers
from keras import applications
from keras import backend as K
from os import listdir, makedirs
from keras.utils.data_utils import Sequence
from os.path import join, exists, expanduser
from keras.models import Sequential, Model, load_model
from keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import ModelCheckpoint, TensorBoard, ReduceLROnPlateau
from keras.layers import Conv2D, MaxPooling2D, Dense, GlobalAveragePooling2D, Activation, Dropout, Flatten, Dense, Input
from keras.optimizers import Adam, SGD  
from keras.utils import plot_model,  img_to_array, load_img
from keras.applications import VGG16,MobileNetV2
from keras.utils import plot_model

@st.cache_resource
def load_bar():
    progress_text = "Operation in progress. Please wait."
    my_bar = st.progress(0, text=progress_text)
    for percent_complete in range(100):
        time.sleep(0.08)
        my_bar.progress(percent_complete + 1, text=progress_text)
    time.sleep(1)
    my_bar.empty()

def train(x):
    load_bar()
    st.write("Starting Model to train the Obtained Data...")
    os.makedirs("C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/img/"+x+"/"+"test")
    
    print("Model Training Initated")
    st.subheader("Initiating Model Training")
    st.write("Starting Model to train the Obtained Data...")
    
    def copy_folder(src, dst):
        try:
            if os.path.exists(dst):
                shutil.rmtree(dst)  # Remove existing destination folder
            shutil.copytree(src, dst)
            print(f"Folder copied successfully from {src} to {dst}")
        except shutil.Error as e:
            print(f"Error copying directory: {e}")
        except PermissionError as e:
            print(f"Permission denied: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")

    # Specify the source and destination paths
    src_folder = 'C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/test'
    dst_folder = "C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/img/"+x+"/"+"test"

    # Copy the folder
    copy_folder(src_folder, dst_folder)
            
    epochs = 5
    path = "C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/img/"+x+'/'
    classes = os.listdir(path)
    def display_four_class_images(random_number):
        for i in classes:
            new_path = path + i
            random_image = os.listdir(new_path)[random_number]
            print(new_path + '/' +random_image)
            im = cv2.imread(new_path + '/' + random_image)[:,:,::-1]
            print(im)
            print(im.shape,im.dtype)
            plt.imshow(im)
            plt.show()
    display_four_class_images(100)
    
    def dataset_size(path, classes):
        size = []
        for i in classes:
            size.append(len(os.listdir(path + i)))
            df = pd.DataFrame(columns = ['Type', 'No_of_Images'])
        df['Type'] = classes
        df['No_of_Images'] = size
        
        return df

    dataset_size(path, classes)

    def average_image_size(label_name):
        r, g, b = [], [], []
        for image in os.listdir(path + label_name):
            im = cv2.imread(path + label_name+'/'+image)
            r.append(im.shape[0])
            g.append(im.shape[1])
            b.append(im.shape[2])
                
        return (sum(r)/len(r), sum(g)/len(g), sum(b)/len(b))

    for label in classes:
        print(label, average_image_size(label))
        print()
        st.write("Training Data")
        st.write(label, average_image_size(label))

    def image_extensions(label_name):
        extension = []
        for image in os.listdir(path + label_name):
            extension.append(image.split('.')[-1])
                
        return list(set(extension))
    
    for label in classes:
        st.write("class Details")
        print(label, image_extensions(label))

    train_data_generator =  ImageDataGenerator(rotation_range=40,
                                        width_shift_range=0.2,
                                        height_shift_range=0.2,
                                        rescale=1./255,
                                        shear_range=0.2,
                                        zoom_range=0.2,
                                        horizontal_flip=True,
                                        fill_mode='nearest',
                                        validation_split = 0.25)

    train_dataset = train_data_generator.flow_from_directory(
                                        path,
                                        target_size = (128, 128),
                                        class_mode = "categorical",
                                        batch_size = 16,
                                        subset = "training")

    val_dataset = train_data_generator.flow_from_directory(
                                        path,
                                        target_size = (128, 128),
                                        class_mode = "categorical",
                                        batch_size = 16,
                                        subset = "validation")
    
    input_layer = Input(shape = (128, 128, 3))
    
    st.info("Model Training initiated...")
    
    vgg_model = VGG16(include_top=False,weights="imagenet",classes=train_dataset.num_classes, input_shape = (128, 128, 3))
    
    vgg16_model = Sequential()
    vgg16_model.add(vgg_model)
    vgg16_model.add(Flatten())
    vgg16_model.add(Dense(16,activation='relu'))
    vgg16_model.add(Dropout(0.25))
    vgg16_model.add(Dense(2,activation='softmax'))
    adam = Adam(learning_rate = 0.0001)

    vgg16_model.compile(optimizer = adam, loss = "categorical_crossentropy", metrics = ["accuracy"])
    vgg16_model.summary()
    history = vgg16_model.fit(train_dataset, epochs = 1, validation_data = val_dataset, verbose = True)
    score = vgg16_model.evaluate(val_dataset)
    print(score)
    print('Test loss:', score[0])
    print('Test accuracy:', score[1])
    st.write(history)
    print("history",history.history["accuracy"])
    
    def visualize_training_epochs(v):
        plt.plot(v.history["accuracy"])
        plt.plot(v.history["val_accuracy"])
        plt.xlabel("Epochs")
        plt.ylabel("Accuracy")
        plt.title("vgg16_model_accuracy")
        plt.legend(["Train", "Validation"])
        plt.show()
        
        plt.plot(v.history["loss"])
        plt.plot(v.history["val_loss"])
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.title("vgg16_model_loss")
        plt.legend(["Train", "Validation"])
        plt.show()
                
    visualize_training_epochs(history)
    vgg16_model.save(x+".h5")
    print(val_dataset.class_indices)


    print(val_dataset.classes)
    print(len(val_dataset))

    predictions = vgg16_model.predict(val_dataset)
    print(predictions)
    
    prediction_class = np.argmax(predictions, axis = 1)
    print(prediction_class)
    len(prediction_class)
    
    st.success("Model Training Completed sucessfully...")


st.header("Model trainig for piracy detection")
st.info("Be Sure You have uploaded the Data")

l = os.listdir("C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/img/")
x = st.selectbox("Select The Data Source to Train",l)

st.write(x)

if st.button("start training"):
    train(x)