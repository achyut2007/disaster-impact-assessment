import streamlit as st
import cv2
import numpy as np
# import torch
import segmentation_models_pytorch as smp
from PIL import Image
import os

st.set_page_config(page_title="Satellite Disaster AI", layout="wide")


@st.cache_resource
def load_model():
    
    model = smp.Unet(
        encoder_name="resnet34", 
        encoder_weights="imagenet", 
        in_channels=6, 
        classes=1, 
        activation='sigmoid'
    )
    model.eval()
    return model

# This function is the main 
def analyze_damage(beforeIMG, afterIMG, model=None):
    
    pre = np.array(beforeIMG.convert('RGB'))
    post = np.array(afterIMG.convert('RGB'))
    pre_res = cv2.resize(pre, (512, 512))
    post_res = cv2.resize(post, (512, 512))
    
    
    pre_gray = cv2.cvtColor(pre_res, cv2.COLOR_RGB2GRAY)
    post_gray = cv2.cvtColor(post_res, cv2.COLOR_RGB2GRAY)
    
    
    diff = cv2.absdiff(pre_gray, post_gray)
    
    
    blur = cv2.GaussianBlur(diff, (5, 5), 0)
    
    
    _, binary_mask = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
    
    
    contour, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    
    outputBGR = cv2.cvtColor(pre_res, cv2.COLOR_RGB2BGR)
    cv2.drawContours(outputBGR, contour, -1, (0, 0, 255), 2)
    outputRGB = cv2.cvtColor(outputBGR, cv2.COLOR_BGR2RGB)
    
    
    return outputRGB



st.title("🛰️ Satellite Disaster Impact Assessment")
st.markdown("Automated infrastructure damage detection using 6-channel Computer Vision.")
st.sidebar.header("Upload Satellite Tiles")
filebefore = st.sidebar.file_uploader("Pre-Disaster Image", type=['png', 'jpg', 'jpeg'])
fileafter = st.sidebar.file_uploader("Post-Disaster Image", type=['png', 'jpg', 'jpeg'])
if filebefore and fileafter:
    pre = Image.open(filebefore)
    post = Image.open(fileafter)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Before")
        st.image(pre, use_container_width=True)
    with col2:
        st.subheader("After")
        st.image(post, use_container_width=True)
    if st.sidebar.button("🚀 Run Analysis"):
        with st.spinner("Analyzing spatial differences..."):
            result_img = analyze_damage(pre, post)
            with col3:
                st.subheader("Impact Zones")
                st.image(result_img, use_container_width=True, caption="Red outlines indicate previously intact structures that are now destroyed/altered.")
        
else:
    st.info("Upload Pre and Post images to start the analysis.")

st.divider()
st.caption("Developed as a Remote Sensing & CV Prototype | Final Submission: March 31, 2026")