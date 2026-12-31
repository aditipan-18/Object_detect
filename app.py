import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.title("Real-World Object Detection")

@st.cache_resource
def load_model():
    net = cv2.dnn_DetectionModel(
        "frozen_inference_graph.pb",
        "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt")
    net.setInputSize(320, 320)
    net.setInputScale(1.0 / 127.5)
    net.setInputMean((127.5, 127.5, 127.5))
    net.setInputSwapRB(True)
    with open("coco.names", "rt") as f:
        names = f.read().rstrip("\n").split("\n")
    return net, names

net, names = load_model()

choice = st.radio("Input", ["Camera", "Upload image"])
if choice == "Camera":
    file = st.camera_input("Take a photo")
else:
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    photo = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    img = cv2.cvtColor(np.array(photo), cv2.COLOR_RGB2BGR)
    ids, confs, boxes = net.detect(img, confThreshold=0.5)

    if len(ids) == 0:
        st.warning("No object detected")
    else:
        for i, box in zip(np.array(ids).flatten(), boxes):
            x, y = int(box[0]), int(box[1])
            cv2.rectangle(img, box, (0, 255, 0), 2)
            cv2.putText(img, names[i - 1].upper(), (x, y + 30),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)
    st.image(img, channels="BGR")