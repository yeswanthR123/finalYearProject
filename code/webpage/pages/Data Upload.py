import streamlit as st
import os
import glob
import cv2
import time
from PIL import Image
from tqdm import tqdm
import shutil


@st.cache_resource
def load_bar():
    progress_text = "Operation in progress. Please wait."
    my_bar = st.progress(0, text=progress_text)

    for percent_complete in range(100):
        time.sleep(0.08)
        my_bar.progress(percent_complete + 1, text=progress_text)
    time.sleep(1)
    my_bar.empty()


def cleanup_img_directory(img_dir):
    """Deletes all folders inside the img directory."""
    if os.path.exists(img_dir):
        for folder in os.listdir(img_dir):
            folder_path = os.path.join(img_dir, folder)
            if os.path.isdir(folder_path):
                shutil.rmtree(folder_path)
        print(f"Cleaned up all folders inside: {img_dir}")
    else:
        os.makedirs(img_dir)
        print(f"Created new directory: {img_dir}")


def process(x):
    load_bar()
    st.write("Processing...")

    IMG_DIR = "C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/img"
    TRAIN_PATH = "C:/Users/yeswa/Downloads/Compressed/movie_piracy-20240515T172124Z-001/movie_piracy/data/train"

    # Cleanup img directory
    cleanup_img_directory(IMG_DIR)

    # Create new directories for processing
    new_dir = os.path.join(IMG_DIR, x[:-4])
    os.makedirs(new_dir)
    train_dir = os.path.join(new_dir, f"{x[:-4]}_train")
    os.makedirs(train_dir)

    for path in tqdm(glob.glob(TRAIN_PATH + '/*')):
        fname = os.path.basename(path).split('.')[0]
        vidcap = cv2.VideoCapture(path)
        success, image = vidcap.read()
        count = 0
        while success:
            if count % 5 == 0:
                cv2.imwrite(f"{train_dir}/{fname}-{str(count).zfill(4)}.jpg", image)  # Save frame as JPEG
            success, image = vidcap.read()
            count += 1

    # Display progress
    progress_text = "Operation in progress. Please wait."
    my_bar = st.progress(0, text=progress_text)
    for percent_complete in range(100):
        time.sleep(0.01)
        my_bar.progress(percent_complete + 1, text=progress_text)
    time.sleep(1)
    my_bar.empty()

    # Display some images
    st.subheader("Obtained Data")
    images = os.listdir(train_dir)
    if len(images) >= 4:
        for img_name in images[:4]:
            image = Image.open(os.path.join(train_dir, img_name))
            st.image(image, caption=img_name, use_column_width=True)

    st.success("Data Uploaded Successfully. Proceed to the Model Training Section.")
    print("Processing finished.")


st.subheader("Enter the video file for training")

f = st.file_uploader("Upload your video file")
button = st.button("Submit")

try:
    if button:
        if f is not None:
            st.write(f"Processing file: {f.name}")
            process(f.name)
        else:
            st.write("No file uploaded. Please upload a video file.")
except Exception as e:
    st.write(f"An error occurred: {e}")
