from collections import Counter

import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO


@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")  # downloads automatically on first run


st.set_page_config(page_title="Object Detection and Counting")
st.title("Object Detection and Counting")

confidence = st.slider("Minimum confidence", 0.1, 0.9, 0.4)
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    result = load_model().predict(image, conf=confidence, verbose=False)[0]

    # plot() returns a BGR array
    st.image(result.plot(), channels="BGR")

    counts = Counter(result.names[int(c)] for c in result.boxes.cls)
    st.subheader(f"Total objects: {sum(counts.values())}")
    if counts:
        st.table([{"Object": k, "Count": v} for k, v in counts.most_common()])
    else:
        st.info("Nothing detected. Try lowering the confidence.")