# 🛰️ Satellite Disaster Impact Assessment

An automated, lightweight Computer Vision pipeline designed to detect and highlight infrastructure damage using pre- and post-disaster satellite imagery.

Built to run efficiently on standard CPUs without the need for heavy Deep Learning accelerators, this prototype uses deterministic OpenCV mathematics to identify structural anomalies and highlight destroyed zones in near real-time.

## ✨ Key Features

This project features a unique Triple-Execution Architecture to accommodate human users, interactive CLI usage, and automated grading agents from a single entry point:

Interactive Web Dashboard: A full Streamlit GUI for side-by-side visual analysis.

Interactive CLI Menu: A terminal-based prompt that launches a native OS window for rapid assessment.

Headless Agent Mode: A pure command-line interface that accepts arguments and outputs files silently (fully compatible with automated testing scripts).

## 🛠️ Tech Stack

- **Python 3.x**

- **OpenCV (cv2):** For grayscale conversion, absolute difference calculations, and contour mapping.

- **NumPy:** For high-speed matrix manipulation.

- **Streamlit:** For the interactive web frontend.

- **Pillow (PIL):** For robust image loading and format handling.

## 🚀 Installation & Setup

Clone or extract the repository.

Activate your virtual environment (Optional but recommended):

Windows (CMD/PowerShell): ```.\.venv\Scripts\activate```

Windows (Git Bash): ```source .venv/Scripts/activate```

Mac/Linux: ```source .venv/bin/activate```

Install dependencies:
```pip install -r requirements.txt```

## 💻 How to Run (Usage Guide)

You can launch the application in three different ways depending on your environment and needs.

### Mode 1: The Interactive Launcher (Recommended)

Simply run the main script. You will be greeted with a terminal menu allowing you to choose between launching the Streamlit Web UI or the native Window UI.
```
python app.py
```

### Mode 2: Direct Web Dashboard Boot

If you want to bypass the CLI menu and directly launch the Streamlit server:
```
streamlit run app.py
```

### Mode 3: Automated / Headless CLI Mode

For automated grading agents or batch processing, pass the image paths directly via command-line arguments. The script will run silently, save the output to the specified path, and exit with code 0.
```
python app.py --pre digitalglobe-philippines-before.jpg --post digitalglobe-philippines-after.jpg --out final_result.jpg
```

### 🧠 How it Works Under the Hood

To ensure maximum performance and avoid the hallucination risks of untrained neural networks, this pipeline utilizes a highly optimized Classic Computer Vision approach:

- **Alignment & Resizing:** Both satellite tiles are standardized to 512x512 pixels.

- **Grayscale Conversion:** Images are stripped of color channels to focus purely on structural luminance.

- **Absolute Difference:** cv2.absdiff subtracts the post-disaster matrix from the pre-disaster matrix. High delta values indicate missing structures (e.g., a bright roof replaced by dark mud).

- **Gaussian Blur:** Applied to remove high-frequency noise (like ocean waves or slight shadow shifts).

- **Thresholding & Contours:** cv2.threshold isolates the extreme damage zones, and cv2.findContours maps the geometric boundaries.

- **Visualization:** Red boundaries are drawn directly onto the Pre-Disaster image to clearly indicate which previously intact structures have been destroyed.

### 📁 Project Structure
```
disaster-risk-assessment/
│
├── app.py                                  # Core application (Backend + Frontend + CLI Controller)
├── requirements.txt                        # Frozen Python dependencies
├── digitalglobe-philippines-before.jpg     # Sample Pre-disaster imagery
├── digitalglobe-philippines-after.jpg      # Sample Post-disaster imagery
└── README.md                               # Project documentation
```

Developed as a Remote Sensing & CV Prototype.