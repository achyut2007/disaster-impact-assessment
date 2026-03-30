import sys
import subprocess
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit import runtime

# --- 1. BACKEND: PURE COMPUTER VISION LOGIC ---
def analyze_damage(pre_img, post_img):
    # Convert PIL to Numpy and Resize
    pre = np.array(pre_img.convert('RGB'))
    post = np.array(post_img.convert('RGB'))
    pre_res = cv2.resize(pre, (512, 512))
    post_res = cv2.resize(post, (512, 512))
    
    # Grayscale conversion for math
    pre_gray = cv2.cvtColor(pre_res, cv2.COLOR_RGB2GRAY)
    post_gray = cv2.cvtColor(post_res, cv2.COLOR_RGB2GRAY)
    
    # Absolute Difference & Blur
    diff = cv2.absdiff(pre_gray, post_gray)
    blur = cv2.GaussianBlur(diff, (5, 5), 0)
    
    # Thresholding & Contours
    _, binary_mask = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw RED outlines on the PRE-DISASTER image
    output_bgr = cv2.cvtColor(pre_res, cv2.COLOR_RGB2BGR)
    cv2.drawContours(output_bgr, contours, -1, (0, 0, 255), 2)
    output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
    
    return output_rgb

# --- 2. FRONTEND: STREAMLIT UI ---
def run_gui():
    st.set_page_config(page_title="Disaster AI", layout="wide")
    st.title("🛰️ Satellite Disaster Impact Assessment")
    st.markdown("Automated infrastructure damage detection using Computer Vision.")

    # Sidebar Uploaders
    st.sidebar.header("Upload Satellite Tiles")
    pre_file = st.sidebar.file_uploader("Pre-Disaster Image", type=['png', 'jpg', 'jpeg'])
    post_file = st.sidebar.file_uploader("Post-Disaster Image", type=['png', 'jpg', 'jpeg'])

    if pre_file and post_file:
        img_pre = Image.open(pre_file)
        img_post = Image.open(post_file)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Before")
            st.image(img_pre, use_container_width=True)
        
        with col2:
            st.subheader("After")
            st.image(img_post, use_container_width=True)
            
        if st.sidebar.button("🚀 Run Analysis"):
            with st.spinner("Analyzing spatial differences..."):
                result_img = analyze_damage(img_pre, img_post)
                
                with col3:
                    st.subheader("Impact Zones")
                    st.image(result_img, use_container_width=True, caption="Red outlines indicate destroyed/altered structures.")
                    st.error("⚠️ Critical Alert: Massive structural anomalies detected in the highlighted regions.")
    else:
        st.info("Upload Pre and Post images to start the analysis.")
    
    st.divider()
    st.caption("Developed as a Remote Sensing & CV Prototype | Final Submission: March 31, 2026")

# --- 3. EXECUTION CONTROLLER ---
if __name__ == "__main__":
    # 1. If Streamlit is already running us, execute the GUI
    if runtime.exists():
        run_gui()
    
    # 2. If the user typed `python app.py`, act as a launcher
    else:
        print("\n" + "#"*50)
        print("🚀 CUSTOM BOOT SEQUENCE INITIATED")
        print("Starting Web App... Please wait for the browser to open.")
        print("#"*50 + "\n")
        
        try:
            # This cleanly isolates the Streamlit server from your current terminal session
            # using the exact python environment (.venv) you are currently in.
            subprocess.run([sys.executable, "-m", "streamlit", "run", __file__])
        except KeyboardInterrupt:
            # Catches the user pressing Ctrl+C to stop the server cleanly
            print("\n✅ Server shut down successfully.")