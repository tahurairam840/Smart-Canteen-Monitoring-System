# Smart Canteen Monitoring System

An AI-powered camera monitoring application designed to monitor designated areas using computer vision and real-time person detection.

The application uses Python, OpenCV, MediaPipe and Streamlit to process camera feeds, monitor selected zones, track people and generate monitoring records.

## Features

- **Live Camera Monitoring:** Monitor live video feeds using an available webcam or supported virtual camera.
- **Person Detection:** Detect people using AI-based computer vision.
- **Monitoring Zone Selection:** Draw and define custom monitoring zones.
- **Inside/Outside Tracking:** Identify and count people inside and outside the selected monitoring area.
- **Real-Time Monitoring:** Display detection information and monitoring statistics on the video feed.
- **Automatic Video Recording:** Record monitoring footage in automatically managed five-minute segments.
- **Reports:** Generate CSV and JSON reports containing monitoring information.
- **Analysis History:** Access previously generated monitoring records and analysis results.
- **Video Processing:** Extract and process video frames for analysis.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| OpenCV | Image and video processing |
| MediaPipe | Person detection and computer vision |
| NumPy | Numerical operations |
| Pandas | Data processing and reports |
| Pillow | Image processing |
| Streamlit Drawable Canvas | Interactive monitoring-zone selection |
| Streamlit WebRTC | Real-time video streaming |
| PyAV | Audio/video processing |
| ImageIO-FFmpeg | Video processing support |

## Project Structure

```text
Smart_Canteen_Monitoring/
│
├── .github/                 # GitHub configuration
│
├── data/                    # Application data
│
├── models/                  # AI model files
│
├── outputs/                 # Generated recordings and reports
│
├── roboflow_dataset/        # Dataset files
│
├── temp_uploads/            # Temporary uploaded files (if present)
│
├── app.py                   # Main Streamlit application
│
├── canvas_test.py           # Canvas testing script
│
├── extract_frames.py        # Video frame extraction script
│
├── requirements.txt         # Python dependencies
│
├── .gitignore               # Git ignored files
│
└── README.md                # Project documentation
```

## Prerequisites

Before running the application, install:

- Python 3 (use a version compatible with the dependencies)
- Git
- pip (Python package manager)
- Visual Studio Code or another Python IDE (optional)
- Webcam or supported virtual camera

## Installation and Setup

Follow these steps to download and run the project on Windows.

### Step 1: Clone the Repository

Open PowerShell or Command Prompt and execute:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project folder:

```bash
cd Smart_Canteen_Monitoring
```

### Step 2: Create a Virtual Environment

Create an isolated Python environment:

```bash
python -m venv .venv
```

### Step 3: Create Required Output Folders

Before running the application, create the folders used to store generated recordings and reports.

```powershell
mkdir outputs
mkdir temp_uploads
```

- `outputs/` – Stores generated video recordings, CSV reports, JSON reports and other analysis results.
- `temp_uploads/` – Stores temporary files uploaded during application usage.

**Note:** If these folders already exist in the repository, you do not need to create them again.

The application may generate files inside these folders while running.

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### Step 5: Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install all required packages:

```bash
pip install -r requirements.txt
```

This installs the dependencies listed in `requirements.txt`.

### Step 6: Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will start locally and Streamlit will provide a browser URL, usually:

```text
http://localhost:8501
```

Open the URL in your browser to access the application.

## Requirements

The project dependencies are maintained in `requirements.txt`.

```text
streamlit
opencv-python
mediapipe
pandas
numpy
Pillow
streamlit-drawable-canvas
streamlit-webrtc
av
imageio-ffmpeg
```

## Running the Project Again

Whenever you want to run the application after the initial setup:

1. Open the project folder.
2. Open PowerShell or Command Prompt.
3. Activate the virtual environment.
4. Run the Streamlit application.

```powershell
.venv\Scripts\Activate.ps1
streamlit run app.py
```

## Updating the Project

To get the latest changes from GitHub:

```bash
git pull origin main
```

If new dependencies have been added, update your environment:

```bash
pip install -r requirements.txt
```

## Troubleshooting

**1. Python or pip is not recognized**

Check whether Python is installed:

```bash
python --version
```

**2. ModuleNotFoundError**

Install the project dependencies:

```bash
pip install -r requirements.txt
```

**3. Camera is not detected**

- Check camera permissions in Windows.
- Close other applications that may be using the camera.
- Verify that the correct camera device is selected.
- Check whether the camera or virtual camera is available.

**4. Streamlit command is not recognized**

Activate the virtual environment and run:

```bash
python -m streamlit run app.py
```

**5. AI model or dataset not found**

Verify that the required files are present in the `models/` and `data/` directories and that the application is using the correct file paths.

## Important Notes

- Each developer should create their own virtual environment.
- The `.venv/` folder should not be uploaded to GitHub.
- Keep `requirements.txt` updated whenever dependencies change.
- Ensure all required model and dataset files are available before running the application.
- Generated recordings and reports may be stored locally in the `outputs/` directory.
- Do not upload passwords, API keys, private recordings or sensitive information to GitHub.

## Team Project

**Project:** Smart Canteen Monitoring

**Repository:** Smart_Canteen_Monitoring

**Purpose:** AI-powered camera monitoring and computer vision-based analysis.

---

Developed using Python, OpenCV, MediaPipe and Streamlit.
