# Live Webcam Pose Detection - Complete Setup Guide

## 🚀 Quick Start

### Prerequisites
- Python 3.8, 3.9, 3.10, or 3.11 (recommended: 3.10)
- Webcam connected to your computer
- Modern web browser (Chrome, Firefox, Edge)
- Stable internet connection (for first-time model download)

---

## 📦 Installation

### Step 1: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv pose_env
pose_env\Scripts\activate

# macOS/Linux
python3 -m venv pose_env
source pose_env/bin/activate
```

### Step 2: Install Dependencies

#### Option A: Install All at Once
```bash
pip install streamlit streamlit-webrtc tensorflow tensorflow-hub opencv-python numpy av pillow
```

#### Option B: Use Requirements File

Create `requirements.txt`:
```txt
streamlit==1.31.0
streamlit-webrtc==0.47.1
tensorflow==2.15.0
tensorflow-hub==0.15.0
opencv-python==4.9.0.80
numpy==1.24.3
av==11.0.0
pillow==10.2.0
```

Then install:
```bash
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
python -c "import streamlit; import cv2; import tensorflow as tf; print('✅ All packages installed successfully!')"
```

---

## 🎬 Running the App

### Method 1: Standard Launch

```bash
streamlit run live_pose_app.py
```

The app will automatically open in your default browser at `http://localhost:8501`

### Method 2: Custom Port

```bash
streamlit run live_pose_app.py --server.port 8080
```

### Method 3: Network Access (Access from other devices)

```bash
streamlit run live_pose_app.py --server.address 0.0.0.0
```

Then access from other devices on your network using: `http://YOUR_IP:8501`

---

## 🖥️ Browser Compatibility

### ✅ Fully Supported
- **Google Chrome** (v90+) - Recommended
- **Microsoft Edge** (v90+) - Recommended
- **Firefox** (v88+)
- **Brave Browser**

### ⚠️ Limited Support
- Safari (may have WebRTC issues)
- Opera

### ❌ Not Supported
- Internet Explorer
- Mobile browsers (use desktop version)

---

## 📸 Using the App

### Initial Setup

1. **Start the App**
   ```bash
   streamlit run live_pose_app.py
   ```

2. **Allow Camera Access**
   - Browser will prompt for camera permission
   - Click "Allow" to grant access
   - If denied, check browser settings

3. **Click START Button**
   - Wait for camera initialization (~2-3 seconds)
   - Model loads automatically (first time only)

### Controls & Settings

#### Sidebar Controls:
- **Confidence Threshold (0.0 - 1.0)**
  - Default: 0.3
  - Lower = more detections (less reliable)
  - Higher = fewer detections (more reliable)
  - Recommended: 0.25-0.35

- **Show Keypoint Labels**
  - Displays keypoint names on video
  - Useful for learning, but can clutter view

- **Show Joint Angles**
  - Displays real-time elbow and knee angles
  - Essential for exercise tracking

### What You'll See

#### Live Video Feed:
- **Green circles**: Detected keypoints
- **Orange lines**: Skeleton connections
- **Info panel (top-left)**:
  - FPS: Frames per second
  - Inference time: Processing speed
  - Joint angles: Elbow and knee measurements

#### Metrics Panel:
- Real-time status indicator
- Current confidence threshold
- Number of keypoints detected

---

## 💪 Exercise Tracking Guide

### Understanding Joint Angles

#### **Elbow Angles**
- **180°**: Arm fully extended
- **90°**: Right angle (perfect push-up bottom)
- **< 90°**: Deep bend

**Use Cases:**
- Bicep curls: Track full range of motion
- Push-ups: Check form (90° at bottom)
- Tricep extensions: Ensure full extension

#### **Knee Angles**
- **180°**: Leg fully extended
- **90°**: Right angle (deep squat)
- **< 90°**: Very deep squat

**Use Cases:**
- Squats: Ensure depth (≤ 90° for deep squat)
- Lunges: Check proper form
- Leg extensions: Verify full range

### Exercise Examples

#### 1. **Push-ups**
- Stand/kneel in front of camera
- Ensure full body visible
- Check elbow angle at bottom: should be ~90°
- Green indicator = good form

#### 2. **Squats**
- Stand facing camera
- Ensure hips and knees visible
- Knee angle at bottom: should be ≤ 90°
- Watch for knee alignment

#### 3. **Bicep Curls**
- Stand sideways to camera
- Track elbow angle change
- Full range: 180° → ~45° → 180°

---

## 🔧 Troubleshooting

### Camera Not Detected

**Problem**: "No camera found" or black screen

**Solutions**:
1. Check if camera is connected and recognized by OS
2. Close other apps using the camera (Zoom, Teams, etc.)
3. Try different browser (Chrome recommended)
4. Check browser camera permissions:
   - Chrome: `chrome://settings/content/camera`
   - Firefox: `about:preferences#privacy`
5. Restart browser after granting permissions

### Slow Performance / Low FPS

**Problem**: FPS < 15, laggy video

**Solutions**:
1. **Close unnecessary applications**
2. **Reduce video quality**:
   ```python
   # In the code, modify video constraints:
   "video": {
       "width": {"ideal": 480},   # Reduce from 640
       "height": {"ideal": 360},  # Reduce from 480
   }
   ```
3. **Use GPU acceleration** (if available):
   ```bash
   # Check GPU availability
   python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
   ```
4. **Update graphics drivers**

### Model Loading Error

**Problem**: "Failed to load model" or long loading time

**Solutions**:
1. **Check internet connection** (model downloads from TensorFlow Hub)
2. **Clear Streamlit cache**:
   ```bash
   streamlit cache clear
   ```
3. **Manual model download**:
   ```python
   import tensorflow_hub as hub
   hub.resolve("https://tfhub.dev/google/movenet/singlepose/lightning/4")
   ```

### WebRTC Connection Issues

**Problem**: "Failed to start stream" or disconnection

**Solutions**:
1. **Check firewall settings** (allow port 8501)
2. **Try different browser**
3. **Disable VPN** (can interfere with WebRTC)
4. **Use localhost** instead of network IP
5. **Update browser** to latest version

### Keypoints Not Detected

**Problem**: No skeleton visible, low confidence

**Solutions**:
1. **Improve lighting** (bright, even lighting)
2. **Move closer to camera** (fill 60-80% of frame)
3. **Remove background clutter**
4. **Lower confidence threshold** (0.2 instead of 0.3)
5. **Stand directly facing camera**
6. **Avoid wearing baggy clothes** (fitted clothes detect better)

---

## ⚙️ Advanced Configuration

### Performance Tuning

#### For Speed (Lower Quality):
```python
# In code, change model URL:
MODEL_URL = "https://tfhub.dev/google/movenet/singlepose/lightning/4"
# Input: 192×192, Faster
```

#### For Accuracy (Slower):
```python
MODEL_URL = "https://tfhub.dev/google/movenet/singlepose/thunder/4"
# Input: 256×256, More accurate
```

### Custom Video Resolution

```python
# Modify media_stream_constraints in webrtc_streamer:
"video": {
    "width": {"min": 480, "ideal": 640, "max": 1280},
    "height": {"min": 360, "ideal": 480, "max": 720},
    "frameRate": {"ideal": 30, "max": 60}
}
```

### GPU Memory Configuration

```python
# Add at top of script for GPU optimization:
import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Set memory growth
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU configured: {len(gpus)} device(s)")
    except RuntimeError as e:
        print(f"⚠️ GPU configuration error: {e}")
```

---

## 🌐 Deployment Options

### Option 1: Local Network Access

```bash
# Find your IP address
# Windows: ipconfig
# macOS/Linux: ifconfig or ip addr

# Run with network access
streamlit run live_pose_app.py --server.address 0.0.0.0 --server.port 8501

# Access from other devices:
# http://YOUR_IP:8501
```

### Option 2: Streamlit Community Cloud

**Note**: Webcam access doesn't work on Streamlit Cloud (requires local browser access)

Alternative: Deploy as image/video upload app instead

### Option 3: Docker Deployment

Create `Dockerfile`:
```dockerfile
FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY live_pose_app.py .

EXPOSE 8501

CMD ["streamlit", "run", "live_pose_app.py", "--server.address=0.0.0.0"]
```

Build and run:
```bash
docker build -t pose-detection .
docker run -p 8501:8501 pose-detection
```

---

## 📊 Performance Benchmarks

### Expected Performance

| Hardware | FPS | Inference Time | Experience |
|----------|-----|----------------|------------|
| High-end GPU (RTX 3080) | 60+ | 8-12ms | Excellent |
| Mid-range GPU (GTX 1660) | 40-50 | 15-20ms | Great |
| CPU (i7-10700K) | 20-30 | 30-40ms | Good |
| CPU (i5-8400) | 15-20 | 50-60ms | Acceptable |
| Laptop CPU (i5-1135G7) | 10-15 | 60-80ms | Usable |

### Optimization Tips

1. **Close background apps** (especially video/3D apps)
2. **Use Chrome** (best WebRTC performance)
3. **Reduce video resolution** if needed
4. **Ensure good lighting** (helps detection accuracy)
5. **Update GPU drivers** if using GPU

---

## 🔒 Privacy & Security

### Data Handling
- ✅ **All processing is local** (on your machine)
- ✅ **No data is stored** or transmitted to servers
- ✅ **No video recording** unless explicitly enabled
- ✅ **Model runs in your browser/computer**

### Camera Permissions
- Only your browser has camera access
- You can revoke permission anytime
- Camera is only active when app is running

---

## 📚 Additional Resources

### Documentation
- [Streamlit WebRTC Docs](https://github.com/whitphx/streamlit-webrtc)
- [MoveNet Model Card](https://tfhub.dev/google/movenet/singlepose/lightning/4)
- [TensorFlow Hub](https://www.tensorflow.org/hub)

### Video Tutorials
- Streamlit WebRTC Setup
- Pose Detection Basics
- Exercise Form Analysis

### Community Support
- [Streamlit Forum](https://discuss.streamlit.io/)
- [TensorFlow Community](https://www.tensorflow.org/community)
- GitHub Issues (for bug reports)

---

## 🆘 Getting Help

### Before Asking for Help
1. Check this troubleshooting guide
2. Verify all dependencies are installed
3. Try in different browser
4. Check browser console for errors (F12)

### Provide These Details
- Operating System and version
- Python version: `python --version`
- Browser and version
- Error messages (full text)
- Steps to reproduce the issue

### Where to Get Help
- GitHub Issues (for code bugs)
- Streamlit Forum (for deployment issues)
- Stack Overflow (for general Python/TensorFlow questions)

---

## 🎉 Success Checklist

Before starting, ensure:
- ✅ Python 3.8+ installed
- ✅ Webcam connected and working
- ✅ All dependencies installed
- ✅ Camera permissions granted
- ✅ Good lighting in room
- ✅ Adequate free space (2-3 meters from camera)

**Ready to go? Run:** `streamlit run live_pose_app.py` 🚀

---

## 📝 Quick Reference

### Essential Commands
```bash
# Install dependencies
pip install streamlit streamlit-webrtc tensorflow tensorflow-hub opencv-python numpy av

# Run app
streamlit run live_pose_app.py

# Clear cache
streamlit cache clear

# Check versions
pip list | grep -E "streamlit|tensorflow|opencv"
```

### Keyboard Shortcuts (in app)
- **R**: Reload/restart app
- **C**: Clear cache
- **Ctrl+C**: Stop app (in terminal)

### Browser Shortcuts
- **F11**: Full screen mode
- **F12**: Open developer console
- **Ctrl+Shift+R**: Hard refresh

