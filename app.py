import streamlit as st
import tensorflow as tf
from tensorflow.keras import models
import numpy as np
import cv2

model = models.load_model('face_mask_detector.keras')

class_labels = ["not wearing mask", "wearing mask"]

st.title('Face Mask Detection')

image_path = st.text_input('Enter Image Path')

if st.button('Predict'):
  image = cv2.imread(image_path)[:, :, 0]
  image = cv2.resize(image, (100, 100))
  image = np.invert(np.array([image]))
  output = model.predict(image)
  np.argmax(output)
  output = class_labels[np.argmax(output)]

  stn = 'Person in the image is ' + str(output) + '.'
  st.header(stn)
