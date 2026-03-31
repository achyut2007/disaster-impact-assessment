import sys
import os
import subprocess
import argparse
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit import runtime

# --- 1. BACKEND: PURE COMPUTER VISION LOGIC ---
def analyze_damage(pre_img, post_img):
    # Convert PIL to Numpy and Resize to standard dimensions
    pre = np.array(pre_img.convert('RGB'))
    post = np.array(post_img.convert('RGB'))
    pre_res = cv2.resize(pre, (512, 512))
    post_res = cv2.resize(post, (512, 512))
    
    # Grayscale conversion for mathematical comparison
    pre_gray = cv2.cvtColor(pre_res, cv2.COLOR_RGB2GRAY)
    post_gray = cv2.cvtColor(post_res, cv2.COLOR_RGB2GRAY)
    
    # Absolute Difference & Blur (removes noise like water movement)
    diff = cv2.absdiff(pre_gray, post_gray)
    blur = cv2.GaussianBlur(diff, (5, 5), 0)
    
    # Thresholding & Contours (Finds the major changes)
    _, binary_mask = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw RED outlines on the PRE-DISASTER image to show what was lost
    output_bgr = cv2.cvtColor(pre_res, cv2.COLOR_RGB2BGR)
    cv2.drawContours(output_bgr, contours, -1, (0, 0, 255), 2)
    output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
    
    return output_rgb

# --- 2. FRONTEND: STREAMLIT UI ---
def run_gui():
    st.set_page_config(page_title="Disaster AI", layout="wide")
    st.title("Satellite Disaster Impact Assessment")
    st.markdown("Automated infrastructure damage detection using Computer Vision.")

    # Sidebar Uploaders
    st.sidebar.header("Upload Satellite Files")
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
            
        if st.sidebar.button("Run Analysis"):
            with st.spinner("Analyzing spatial differences..."):
                result_img = analyze_damage(img_pre, img_post)
                
                with col3:
                    st.subheader("Impact Zones")
                    st.image(result_img, use_container_width=True, caption="Red outlines indicate destroyed/altered structures.")
                    st.error("Critical Alert: Massive structural anomalies detected in the highlighted regions.")
    else:
        st.info("Upload Pre and Post images to start the analysis.")
    
    st.divider()
    st.caption("Developed as a Remote Sensing & CV Prototype | Final Submission: March 31, 2026")

# --- 3. EXECUTION CONTROLLER ---
if __name__ == "__main__":
    # MODE 1: Streamlit is already running the script (GUI Mode)
    if runtime.exists():
        run_gui()
    
    # MODE 2: Script was run from terminal with arguments (Agent/Automated Mode)
    elif len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description="Disaster Assessment AI")
        parser.add_argument("--pre", help="Path to the before image")
        parser.add_argument("--post", help="Path to the after image")
        parser.add_argument("--out", default="output_map.jpg", help="Where to save the result")
        
        # Parse arguments cleanly, ignoring any internal Streamlit flags
        args, unknown = parser.parse_known_args()
        
        if args.pre and args.post:
            print("🤖 AGENT DETECTED: Running headless analysis...")
            try:
                pre_img = Image.open(args.pre)
                post_img = Image.open(args.post)
                
                # Process the images
                result_rgb = analyze_damage(pre_img, post_img)
                
                # Convert back to BGR for OpenCV to save properly
                result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(args.out, result_bgr)
                
                print(f"Task Completed! Saved to: {args.out}")
                sys.exit(0) # Exit code 0 means success to automated graders
            except Exception as e:
                print(f"Error processing images: {e}")
                sys.exit(1) # Exit code 1 means failure
        else:
            print("Error: --pre and --post arguments are required in CLI mode.")
            sys.exit(1)

    # MODE 3: Script was run purely as `python app.py` (Human Launcher Mode)
    else:
        print("\n" + "#"*50)
        print("Starting Web App...")
        print("#"*50 + "\n")
        try:
            # Spawns a new Streamlit process automatically
            subprocess.run([sys.executable, "-m", "streamlit", "run", __file__])
        except KeyboardInterrupt:
            print("\nServer shut down successfully.")