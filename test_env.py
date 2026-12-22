
import sys
import torch
import cv2
import streamlit
import transformers
import mediapipe

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)
print("CUDA available:", torch.cuda.is_available())

print("\nEnvironment setup successful!")
