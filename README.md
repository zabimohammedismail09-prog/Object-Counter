# Object Detection and Counting

A web app that detects objects in an uploaded image, draws labelled boxes and counts each object type.

**Live demo:** https://ismail-object-counter.streamlit.app

## Features
- Upload JPG or PNG images
- Adjustable confidence threshold
- Total and per-class object counts

## Tools
Python, Ultralytics YOLO11 (pretrained), Streamlit

## Run locally
    pip install -r requirements.txt
    streamlit run Vision_app.py

## Limitations
Detects only the object classes the pretrained model knows. Small or overlapping objects may be missed.
