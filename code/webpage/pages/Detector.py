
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


import numpy as np
from skimage import io, color, transform
from scipy.spatial.distance import cosine

def load_and_preprocess_image(image_path, target_size=(128, 128)):
    # Load the image
    image = io.imread(image_path)
    
    # Convert to grayscale (optional, depending on your use case)
    image_gray = color.rgb2gray(image)
    
    # Resize the image to the target size
    image_resized = transform.resize(image_gray, target_size)
    
    # Flatten the image to create a feature vector
    image_flattened = image_resized.flatten()
    
    return image_flattened

def cosine_similarity(vector1, vector2):
    # Compute cosine similarity
    similarity = 1 - cosine(vector1, vector2)
    return similarity





@st.cache_resource
def load_bar():
    
        progress_text = "Operation in progress. Please wait."
        my_bar = st.progress(0, text=progress_text)

        for percent_complete in range(100):
            time.sleep(0.08)
            my_bar.progress(percent_complete + 1, text=progress_text)
        time.sleep(1)
        my_bar.empty()


def process(x):
    load_bar()
    st.write("processing....")        
    PATH_fire = "C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/train1"
    folder_path = f"C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/img1/{x[:-4]}"
    
    # Create necessary directories
    os.makedirs(folder_path)
    os.makedirs(f"{folder_path}/{x[:-4]}_train")
    
    try:
        # Process video files
        for path in tqdm(glob.glob(PATH_fire + '/*')):
            fname = os.path.basename(path).split('.')[0]
            vidcap = cv2.VideoCapture(path)
            success, image = vidcap.read()
            count = 0
            while success:
                if count % 5 == 0:
                    cv2.imwrite(f"{folder_path}/{x[:-4]}_train/{fname}-{str(count).zfill(4)}.jpg", image)  # save frame as JPEG file
                success, image = vidcap.read()
                count += 1
        
        progress_text = "Operation in progress. Please wait."
        my_bar = st.progress(0, text=progress_text)
        for percent_complete in range(100):
            time.sleep(0.01)
            my_bar.progress(percent_complete + 1, text=progress_text)
        time.sleep(1)
        my_bar.empty()
        
        st.subheader("Obtained Data")
        x1 = os.listdir(folder_path + '/' + x[:-4] + "_train")
        a, b, c, d = x1[11], x1[210], x1[100], x1[301]
        
        # Display extracted images
        image = Image.open(folder_path + '/' + x[:-4] + "_train" + '/' + a)
        st.image(image, caption='a', use_column_width=True)
        image = Image.open(folder_path + '/' + x[:-4] + "_train" + '/' + b)
        st.image(image, caption='b', use_column_width=True)
        image = Image.open(folder_path + '/' + x[:-4] + "_train" + '/' + c)
        st.image(image, caption='c', use_column_width=True)
        
        st.info("Detecting Piracy contents...")
        
        x1 = f"C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/img/{x[:-4]}/{x[:-4]}_train"
        x2 = f"{folder_path}/{x[:-4]}_train"
        
        l1, l2 = os.listdir(x1), os.listdir(x2)
        print(os.listdir(x1))
        print(os.listdir(x2))
        
        sim, diff = 0, 0
        for i in range(min(len(l1), len(l2))):
            # Load and preprocess the images
            image_vector1 = load_and_preprocess_image(x1 + "/" + l1[i])
            image_vector2 = load_and_preprocess_image(x2 + "/" + l2[i])
            
            # Compute cosine similarity
            similarity = cosine_similarity(image_vector1, image_vector2)
            print(f"Cosine Similarity: {similarity}")
            if similarity > 0.77:
                sim += 1
            else:
                diff += 1
        
        print("Number of similarity contents found: ", sim)
        print("Number of Dissimilar contents found: ", diff)
        st.subheader("Result:")
        if sim>=diff:
            st.error("Piracy Content Found in your Data")
        else:
            st.success("No piracy contents found.")
    
    finally:
        # Delete the temporary folder inside img1
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
            st.info(f"Temporary folder '{folder_path}' has been deleted.")

            
    
    
             
st.subheader("Enter the video file going to Detect Piracy")

f = st.file_uploader("file")
button = st.button("submit")
# menu = ["Data Upload","Model Training"]
if button:
    st.write(f.name)
    path = "C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/input/" + f.name
    process(f.name)

                            
                
                
                
   
        
    