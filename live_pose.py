"""
Live Webcam Pose Detection - Streamlit Web App
==============================================
Real-time pose detection with webcam streaming in browser.

Run with: streamlit run live_pose_app.py

Requirements:
pip install streamlit streamlit-webrtc tensorflow tensorflow-hub opencv-python numpy av
"""

import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from typing import List, Tuple
import queue
import threading
import time

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="Live Pose Detection",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CONSTANTS
# =============================================================================

MODEL_URL = "https://tfhub.dev/google/movenet/singlepose/lightning/4"

KEYPOINT_DICT = {
    'nose': 0, 'left_eye': 1, 'right_eye': 2, 'left_ear': 3, 'right_ear': 4,
    'left_shoulder': 5, 'right_shoulder': 6, 'left_elbow': 7, 'right_elbow': 8,
    'left_wrist': 9, 'right_wrist': 10, 'left_hip': 11, 'right_hip': 12,
    'left_knee': 13, 'right_knee': 14, 'left_ankle': 15, 'right_ankle': 16
}

SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 7), (7, 9),
    (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13),
    (13, 15), (12, 14), (14, 16)
]

# Color scheme
KEYPOINT_COLOR = (0, 255, 0)      # Green
SKELETON_COLOR = (255, 100, 0)    # Orange
TEXT_COLOR = (0, 255, 255)        # Yellow
PANEL_BG = (40, 40, 40)           # Dark gray

# =============================================================================
# MODEL LOADING (CACHED)
# =============================================================================

@st.cache_resource
def load_pose_model():
    """Load MoveNet model from TensorFlow Hub (cached for performance)"""
    with st.spinner("🔄 Loading MoveNet model... (This happens once)"):
        model = hub.load(MODEL_URL)
        movenet = model.signatures['serving_default']
    return movenet

# =============================================================================
# POSE DETECTION FUNCTIONS
# =============================================================================

def preprocess_frame(frame: np.ndarray) -> tf.Tensor:
    """
    Preprocess frame for MoveNet model.
    
    Args:
        frame: BGR image from webcam
        
    Returns:
        Preprocessed tensor (1, 192, 192, 3)
    """
    # Resize to model input size
    img = cv2.resize(frame, (192, 192))
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    # Convert to int32 tensor
    return tf.convert_to_tensor(img, dtype=tf.int32)

def run_inference(model, img_tensor: tf.Tensor) -> np.ndarray:
    """
    Run pose detection inference.
    
    Args:
        model: MoveNet model
        img_tensor: Preprocessed image tensor
        
    Returns:
        Keypoints array (17, 3) with [y, x, confidence]
    """
    outputs = model(img_tensor)
    keypoints = outputs['output_0'].numpy()
    return np.squeeze(keypoints)

def calculate_angle(keypoints: np.ndarray, p1_idx: int, p2_idx: int, p3_idx: int) -> float:
    """
    Calculate angle between three keypoints.
    
    Args:
        keypoints: Array of keypoints
        p1_idx: First point index
        p2_idx: Vertex point index
        p3_idx: Third point index
        
    Returns:
        Angle in degrees or None
    """
    p1, p2, p3 = keypoints[p1_idx], keypoints[p2_idx], keypoints[p3_idx]
    
    # Check confidence
    if min(p1[2], p2[2], p3[2]) < 0.3:
        return None
    
    # Extract coordinates
    a = np.array([p1[1], p1[0]])
    b = np.array([p2[1], p2[0]])
    c = np.array([p3[1], p3[0]])
    
    # Calculate angle
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    
    return np.degrees(angle)

def draw_pose_on_frame(frame: np.ndarray, keypoints: np.ndarray, 
                       confidence_threshold: float, show_labels: bool) -> np.ndarray:
    """
    Draw pose keypoints and skeleton on frame.
    
    Args:
        frame: Original frame
        keypoints: Detected keypoints
        confidence_threshold: Minimum confidence to display
        show_labels: Whether to show keypoint labels
        
    Returns:
        Frame with pose visualization
    """
    height, width, _ = frame.shape
    output = frame.copy()
    
    # Draw skeleton lines
    for start_idx, end_idx in SKELETON_EDGES:
        start_point = keypoints[start_idx]
        end_point = keypoints[end_idx]
        
        if (start_point[2] > confidence_threshold and 
            end_point[2] > confidence_threshold):
            
            # Convert to pixel coordinates
            start_x = int(start_point[1] * width)
            start_y = int(start_point[0] * height)
            end_x = int(end_point[1] * width)
            end_y = int(end_point[0] * height)
            
            # Draw line with gradient effect
            cv2.line(output, (start_x, start_y), (end_x, end_y), 
                    SKELETON_COLOR, 3, cv2.LINE_AA)
    
    # Draw keypoints
    for idx, (y, x, confidence) in enumerate(keypoints):
        if confidence > confidence_threshold:
            cx = int(x * width)
            cy = int(y * height)
            
            # Draw keypoint with border
            cv2.circle(output, (cx, cy), 7, KEYPOINT_COLOR, -1, cv2.LINE_AA)
            cv2.circle(output, (cx, cy), 9, (255, 255, 255), 2, cv2.LINE_AA)
            
            # Add label if enabled
            if show_labels:
                keypoint_name = list(KEYPOINT_DICT.keys())[idx]
                label = keypoint_name[:3].upper()
                
                # Background for text
                (text_width, text_height), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1
                )
                cv2.rectangle(output, 
                            (cx + 12, cy - text_height - 5),
                            (cx + 12 + text_width + 4, cy),
                            PANEL_BG, -1)
                
                # Text
                cv2.putText(output, label, (cx + 14, cy - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_COLOR, 1, cv2.LINE_AA)
    
    return output

def draw_info_panel(frame: np.ndarray, fps: float, inference_time: float,
                   angles: dict, show_angles: bool) -> np.ndarray:
    """
    Draw information panel with metrics.
    
    Args:
        frame: Video frame
        fps: Current FPS
        inference_time: Inference time in ms
        angles: Dictionary of joint angles
        show_angles: Whether to show angle information
        
    Returns:
        Frame with info panel
    """
    output = frame.copy()
    height, width = frame.shape[:2]
    
    # Semi-transparent background
    overlay = output.copy()
    panel_height = 180 if show_angles else 80
    cv2.rectangle(overlay, (10, 10), (280, panel_height), PANEL_BG, -1)
    output = cv2.addWeighted(overlay, 0.7, output, 0.3, 0)
    
    # FPS and inference time
    cv2.putText(output, f"FPS: {fps:.1f}", (20, 35),
               cv2.FONT_HERSHEY_DUPLEX, 0.7, TEXT_COLOR, 2, cv2.LINE_AA)
    cv2.putText(output, f"Inference: {inference_time:.1f}ms", (20, 65),
               cv2.FONT_HERSHEY_DUPLEX, 0.6, (150, 255, 150), 1, cv2.LINE_AA)
    
    # Exercise angles
    if show_angles:
        y_offset = 95
        cv2.putText(output, "Joint Angles:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        
        for name, angle in angles.items():
            y_offset += 22
            if angle is not None:
                text = f"{name}: {angle:.1f}"
                color = TEXT_COLOR if 90 <= angle <= 180 else (100, 100, 255)
            else:
                text = f"{name}: N/A"
                color = (128, 128, 128)
            
            cv2.putText(output, text, (25, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    
    return output

# =============================================================================
# VIDEO PROCESSOR CLASS
# =============================================================================

class PoseVideoProcessor:
    """
    Video processor for real-time pose detection.
    Processes webcam frames and applies pose detection.
    """
    
    def __init__(self):
        self.model = load_pose_model()
        self.confidence_threshold = 0.3
        self.show_labels = False
        self.show_angles = True
        self.fps_history = []
        self.last_time = time.time()
        
    def recv(self, frame):
        """
        Process incoming video frame.
        
        Args:
            frame: Video frame from webcam
            
        Returns:
            Processed frame with pose detection
        """
        # Convert to numpy array
        img = frame.to_ndarray(format="bgr24")
        
        # Measure FPS
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_time) if self.last_time else 0
        self.last_time = current_time
        
        # Smooth FPS
        self.fps_history.append(fps)
        if len(self.fps_history) > 10:
            self.fps_history.pop(0)
        avg_fps = np.mean(self.fps_history)
        
        # Run pose detection
        start_inference = time.time()
        img_tensor = preprocess_frame(img)
        keypoints = run_inference(self.model, img_tensor)
        inference_time = (time.time() - start_inference) * 1000
        
        # Calculate joint angles
        angles = {
            'L Elbow': calculate_angle(keypoints, 5, 7, 9),
            'R Elbow': calculate_angle(keypoints, 6, 8, 10),
            'L Knee': calculate_angle(keypoints, 11, 13, 15),
            'R Knee': calculate_angle(keypoints, 12, 14, 16)
        }
        
        # Draw pose
        img = draw_pose_on_frame(img, keypoints, self.confidence_threshold, self.show_labels)
        
        # Draw info panel
        img = draw_info_panel(img, avg_fps, inference_time, angles, self.show_angles)
        
        # Convert back to video frame
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# =============================================================================
# STREAMLIT UI
# =============================================================================

def main():
    """Main Streamlit application"""
    
    # Title and description
    st.title("🎥 Live Webcam Pose Detection")
    st.markdown("""
    Real-time human pose detection using **MoveNet** model.  
    Detects 17 body keypoints and calculates joint angles for exercise tracking.
    """)
    
    # Sidebar controls
    st.sidebar.title("⚙️ Controls")
    
    # Create processor instance
    if 'processor' not in st.session_state:
        st.session_state.processor = PoseVideoProcessor()
    
    processor = st.session_state.processor
    
    # Confidence threshold
    processor.confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
        help="Minimum confidence to display keypoints"
    )
    
    # Display options
    st.sidebar.subheader("📊 Display Options")
    processor.show_labels = st.sidebar.checkbox(
        "Show Keypoint Labels",
        value=False,
        help="Display keypoint names (may clutter view)"
    )
    
    processor.show_angles = st.sidebar.checkbox(
        "Show Joint Angles",
        value=True,
        help="Display elbow and knee angles"
    )
    
    # Model info
    st.sidebar.markdown("---")
    st.sidebar.subheader("🤖 Model Info")
    st.sidebar.info("""
    **Model:** MoveNet Lightning  
    **Input Size:** 192×192  
    **Keypoints:** 17  
    **Speed:** ~30-60 FPS
    """)
    
    # Instructions
    st.sidebar.markdown("---")
    st.sidebar.subheader("📖 Instructions")
    st.sidebar.markdown("""
    1. Click **START** to begin webcam
    2. Allow camera access in browser
    3. Stand in view of camera
    4. Adjust settings in real-time
    5. Click **STOP** to end session
    """)
    
    # Exercise tips
    st.sidebar.markdown("---")
    st.sidebar.subheader("💪 Exercise Tips")
    st.sidebar.markdown("""
    **Joint Angle Reference:**
    - **Elbow/Knee 90°**: Deep bend
    - **Elbow/Knee 180°**: Fully extended
    - **Squat**: Knee < 90°
    - **Push-up**: Elbow ~90° at bottom
    """)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🎬 Live Video Feed")
        
        # WebRTC configuration for better connectivity
        RTC_CONFIGURATION = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        )
        
        # WebRTC streamer
        webrtc_ctx = webrtc_streamer(
            key="pose-detection",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=lambda: processor,
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 640},
                    "height": {"ideal": 480},
                    "frameRate": {"ideal": 30}
                },
                "audio": False
            },
            async_processing=True,
        )
    
    with col2:
        st.subheader("📈 Real-time Metrics")
        
        # Placeholder for metrics (updated via processor)
        metrics_placeholder = st.empty()
        
        with metrics_placeholder.container():
            st.metric("Status", "🟢 Ready" if webrtc_ctx.state.playing else "⚫ Stopped")
            st.metric("Confidence", f"{processor.confidence_threshold:.2f}")
            st.metric("Keypoints", "17")
        
        # Detected keypoints info
        st.markdown("---")
        st.markdown("**🎯 Detected Keypoints:**")
        
        keypoint_cols = st.columns(2)
        keypoint_list = list(KEYPOINT_DICT.keys())
        
        for idx, keypoint in enumerate(keypoint_list):
            col = keypoint_cols[idx % 2]
            col.markdown(f"• {keypoint.replace('_', ' ').title()}")
    
    # Tips and warnings
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("💡 **Tip:** Ensure good lighting for best results")
    
    with col2:
        st.success("✅ **Works best** with full body in frame")
    
    with col3:
        st.warning("⚠️ **Note:** Single person detection only")
    
    # Technical details (expandable)
    with st.expander("🔬 Technical Details"):
        st.markdown("""
        ### How It Works
        
        1. **Capture**: Webcam streams video at 30 FPS
        2. **Preprocess**: Resize frames to 192×192 pixels
        3. **Inference**: MoveNet predicts 17 keypoints with confidence scores
        4. **Visualization**: Draw skeleton and keypoints on original frame
        5. **Analysis**: Calculate joint angles for exercise tracking
        
        ### Keypoint Structure
        ```
        Head: nose, eyes, ears (5 points)
        Torso: shoulders, hips (4 points)
        Arms: elbows, wrists (4 points)
        Legs: knees, ankles (4 points)
        Total: 17 keypoints
        ```
        
        ### Performance
        - **Inference Time**: 15-30ms per frame
        - **FPS**: 30-60 (depending on hardware)
        - **Latency**: < 100ms end-to-end
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>Built with ❤️ using Streamlit, TensorFlow, and MoveNet</p>
        <p>🔒 Your video is processed locally - nothing is stored or transmitted</p>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# RUN APP
# =============================================================================

if __name__ == "__main__":
    main()