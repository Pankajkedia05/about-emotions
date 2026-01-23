import cv2
import numpy as np

IMG_SIZE = 48

def preprocess_face(face_img):
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
    face_img = face_img / 255.0
    face_img = np.reshape(face_img, (1, IMG_SIZE, IMG_SIZE, 1))
    return face_img
