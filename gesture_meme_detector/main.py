
"""
=============================================================================
  GESTURE MEME DETECTOR
=============================================================================
  A real-time webcam application that detects hand gestures and displays
  a matching meme image.

  How it works:
  1. OpenCV captures live video from your webcam.
  2. MediaPipe HandLandmarker (a PRE-TRAINED machine learning model by Google)
     detects 21 hand landmarks on your hand.
  3. Python rule-based logic (if/else) checks the landmark positions
     to classify the gesture.
  4. A matching meme image is displayed next to the camera feed.

  NOTE: MediaPipe uses a pre-trained ML model for hand detection.
        The gesture classification itself is rule-based Python logic,
        NOT a trained model.
=============================================================================
"""

import cv2               # OpenCV — for webcam capture and image processing
import mediapipe as mp    # MediaPipe — provides the pre-trained hand detection model
import numpy as np        # NumPy — for numerical operations on arrays
import os                 # os — for file path handling
import sys                # sys — for system-level operations
import time               # time — for generating timestamps
import urllib.request     # urllib — for downloading the ML model file


# =============================================================================
# CONFIGURATION
# =============================================================================

# Path to the folder where main.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Path to the folder containing meme images
IMAGES_FOLDER = os.path.join(BASE_DIR, "images")

# Path to the MediaPipe hand landmarker model file
# This file is a pre-trained ML model that detects 21 hand landmarks.
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

# URL to download the model if it's not present locally
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

# Mapping of gesture names to their meme image filenames
GESTURE_IMAGES = {
    "mouth":        "p1.jpg",       # Finger near mouth → p1 photo
    "middle":       "p2.jpg",       # Middle finger 🖕 → p2 photo
    "head":         "p1.jpg",        # Hands near head → p1 photo
    "open_hand":    "p3.png",       # Open hand 🖐️ → p3 photo
    "pointing":     "p5.jpg",       # Pointing finger 👉 → p5 photo
    "none":         "default.jpg",  # No gesture → default image
}

# Window name for the application
WINDOW_NAME = "Gesture Meme Detector"

# Hand landmark connections — defines which landmarks to connect with lines
# when drawing the hand skeleton on the video frame.
# Each tuple (a, b) means "draw a line from landmark a to landmark b".
HAND_CONNECTIONS = [
    # Thumb: wrist → thumb tip
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger: wrist → index tip
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger: connects from index base
    (5, 9), (9, 10), (10, 11), (11, 12),
    # Ring finger: connects from middle base
    (9, 13), (13, 14), (14, 15), (15, 16),
    # Pinky finger: connects from ring base
    (13, 17), (17, 18), (18, 19), (19, 20),
    # Palm base: wrist to pinky base
    (0, 17),
]


# =============================================================================
# HELPER FUNCTION: Download Model
# =============================================================================

def download_model():
    """
    Download the MediaPipe HandLandmarker model file if it doesn't exist.
    
    The model is a pre-trained deep learning model created by Google.
    It detects 21 hand landmarks (finger tips, knuckles, wrist, etc.).
    We download it once and reuse it every time we run the app.
    """
    if os.path.exists(MODEL_PATH):
        print(f"[OK] Model file found: hand_landmarker.task")
        return
    
    print(f"[INFO] Downloading hand landmarker model...")
    print(f"       This only happens once. Please wait...")
    
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"[OK] Model downloaded successfully!")
    except Exception as e:
        print(f"[ERROR] Could not download the model: {e}")
        print(f"        Please download it manually from:")
        print(f"        {MODEL_URL}")
        print(f"        And place it in: {BASE_DIR}")
        sys.exit(1)


# =============================================================================
# HELPER FUNCTION: Load Meme Images
# =============================================================================

def load_meme_images():
    """
    Load all meme images from the images/ folder into a dictionary.
    
    Returns:
        dict: A dictionary mapping gesture names to their loaded images.
              Example: {"peace": <image_array>, "mouth": <image_array>, ...}
    
    If an image file is missing, prints a warning message to help the user.
    """
    images = {}
    
    for gesture_name, filename in GESTURE_IMAGES.items():
        # Build the full path to the image file
        filepath = os.path.join(IMAGES_FOLDER, filename)
        
        # Try to load the image using OpenCV
        img = cv2.imread(filepath)
        
        if img is None:
            # Image could not be loaded — print a helpful error message
            print(f"[WARNING] Could not load image: {filepath}")
            print(f"          Please make sure '{filename}' exists in the 'images/' folder.")
            print()
            
            # Create a placeholder image (dark gray with text) so the app still runs
            placeholder = np.zeros((400, 400, 3), dtype=np.uint8)
            placeholder[:] = (50, 50, 50)  # Dark gray background
            
            # Add text showing which image is missing
            cv2.putText(
                placeholder,
                f"Missing: {filename}",
                (20, 200),                    # Position of the text
                cv2.FONT_HERSHEY_SIMPLEX,     # Font type
                0.7,                          # Font scale
                (0, 0, 255),                  # Color: Red (BGR format)
                2                             # Thickness
            )
            images[gesture_name] = placeholder
        else:
            images[gesture_name] = img
            print(f"[OK] Loaded image: {filename}")
    
    print()  # Empty line for cleaner console output
    return images


# =============================================================================
# HELPER FUNCTION: Resize Image to Match Height
# =============================================================================

def resize_image_to_match_height(image, target_height):
    """
    Resize an image so its height matches the target height,
    while keeping the aspect ratio (proportions) the same.
    
    Args:
        image: The image to resize (NumPy array from OpenCV).
        target_height: The desired height in pixels.
    
    Returns:
        The resized image.
    """
    # Get the current dimensions of the image
    current_height, current_width = image.shape[:2]
    
    # Calculate the scaling factor to match the target height
    scale = target_height / current_height
    
    # Calculate the new width (maintaining aspect ratio)
    new_width = int(current_width * scale)
    new_height = int(target_height)
    
    # Resize the image using OpenCV
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    return resized


# =============================================================================
# HELPER FUNCTION: Count Fingers Up
# =============================================================================

def count_fingers_up(landmarks):
    """
    Count how many fingers are extended (up) based on the 21 MediaPipe landmarks.
    
    MediaPipe Hand Landmarks (21 points):
    ─────────────────────────────────────
    0  = Wrist
    1  = Thumb CMC (base)
    2  = Thumb MCP
    3  = Thumb IP
    4  = Thumb TIP (tip of thumb)
    5  = Index MCP (base)
    6  = Index PIP
    7  = Index DIP
    8  = Index TIP (tip of index finger)
    9  = Middle MCP (base)
    10 = Middle PIP
    11 = Middle DIP
    12 = Middle TIP (tip of middle finger)
    13 = Ring MCP (base)
    14 = Ring PIP
    15 = Ring DIP
    16 = Ring TIP (tip of ring finger)
    17 = Pinky MCP (base)
    18 = Pinky PIP
    19 = Pinky DIP
    20 = Pinky TIP (tip of pinky finger)
    
    A finger is considered "up" if its TIP is higher (lower y-value) than its PIP joint.
    The thumb uses a different rule: it's "up" if the TIP is farther from the palm
    (x-axis comparison) than its IP joint.
    
    Args:
        landmarks: A list of 21 MediaPipe NormalizedLandmark objects.
    
    Returns:
        list: A list of 5 booleans, one for each finger.
              [thumb, index, middle, ring, pinky]
              True = finger is up, False = finger is down.
    """
    fingers = []
    
    # --- THUMB ---
    # The thumb is special: we check x-axis instead of y-axis.
    # If the thumb tip (4) is farther from the wrist than the thumb IP joint (3),
    # the thumb is considered "up".
    # We check both directions to handle left and right hands.
    if landmarks[4].x < landmarks[3].x:
        # Thumb tip is to the LEFT of IP joint
        fingers.append(True)
    else:
        # Thumb tip is to the RIGHT of IP joint
        fingers.append(landmarks[4].x > landmarks[3].x)
    
    # --- INDEX, MIDDLE, RING, PINKY ---
    # For each finger, check if the TIP is above (lower y) the PIP joint.
    # In screen coordinates, y=0 is at the top, so "up" means lower y value.
    
    # Tip landmarks:  8 (index), 12 (middle), 16 (ring), 20 (pinky)
    # PIP landmarks:  6 (index), 10 (middle), 14 (ring), 18 (pinky)
    tip_ids = [8, 12, 16, 20]
    pip_ids = [6, 10, 14, 18]
    
    for tip_id, pip_id in zip(tip_ids, pip_ids):
        # If the tip y-coordinate is LESS than the pip y-coordinate,
        # the finger is pointing UP (remember: y increases downward)
        if landmarks[tip_id].y < landmarks[pip_id].y:
            fingers.append(True)   # Finger is UP
        else:
            fingers.append(False)  # Finger is DOWN
    
    return fingers


# =============================================================================
# HELPER FUNCTION: Detect Gesture
# =============================================================================

def detect_gesture(landmarks, frame_width, frame_height):
    """
    Detect which gesture the user is making based on the hand landmarks.
    
    This function uses RULE-BASED LOGIC (if/else statements), NOT machine learning.
    MediaPipe already detected the landmarks using its ML model — here we just
    analyze the landmark positions to figure out the gesture.
    
    Gesture Rules:
    ──────────────
    1. HANDS NEAR HEAD: The hand (wrist) is in the top third of the frame,
       suggesting the hand is raised near the head. → p3 photo
    2. OPEN HAND 🖐️: All 5 fingers are extended (open palm). → p4 photo
    3. MIDDLE FINGER 🖕: Only middle finger is up, rest are down. → p2 photo
    4. FINGER NEAR MOUTH: Only index finger is up AND the index tip is
       in the upper portion of the frame (near the face/mouth). → p1 photo
    5. NO GESTURE: None of the above patterns match.
    
    Args:
        landmarks: A list of 21 MediaPipe NormalizedLandmark objects.
        frame_width: Width of the video frame in pixels.
        frame_height: Height of the video frame in pixels.
    
    Returns:
        str: The name of the detected gesture.
             One of: "mouth", "middle", "head", "open_hand", "none"
    """
    # Step 1: Count which fingers are up
    fingers = count_fingers_up(landmarks)
    # fingers = [thumb, index, middle, ring, pinky]
    
    total_fingers_up = sum(fingers)
    
    # Step 2: Get key landmark positions (converted to pixel coordinates)
    # MediaPipe gives normalized coordinates (0.0 to 1.0), so we multiply
    # by frame dimensions to get actual pixel positions.
    
    # Wrist position (landmark 0)
    wrist_y = landmarks[0].y * frame_height
    
    # Index finger tip position (landmark 8)
    index_tip_y = landmarks[8].y * frame_height
    index_tip_x = landmarks[8].x * frame_width
    
    # Middle finger tip position (landmark 12)
    middle_tip_y = landmarks[12].y * frame_height
    
    # Step 3: Apply rule-based gesture classification
    
    # --- GESTURE: HANDS NEAR HEAD (p3 photo) ---
    # If the wrist is in the top 30% of the frame, the hand is raised high
    # (near the head), suggesting a "hands near head" gesture.
    if wrist_y < frame_height * 0.30:
        return "head"
    
    # --- GESTURE: OPEN HAND 🖐️ (p4 photo) ---
    # All 5 fingers are extended (open palm)
    if total_fingers_up >= 5:
        return "open_hand"
    
    # --- GESTURE: MIDDLE FINGER 🖕 (p2 photo) ---
    # Only the middle finger (index 2) is up, all other fingers are down.
    if (fingers[2] and not fingers[1] and 
        not fingers[3] and not fingers[4] and
        not fingers[0]):
        return "middle"
    
    # Also accept middle finger with thumb out (common variation)
    if (fingers[2] and not fingers[1] and 
        not fingers[3] and not fingers[4] and
        fingers[0] and total_fingers_up == 2):
        return "middle"
    
    # --- GESTURE: FINGER NEAR MOUTH (p1 photo) ---
    # Only the index finger is up, and it's in the upper portion of the frame
    # (suggesting the finger is near the face/mouth area)
    if (fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]):
        # Check if the index finger tip is in the upper 50% of the frame
        if index_tip_y < frame_height * 0.50:
            return "mouth"
    
    # --- GESTURE: POINTING FINGER 👉 (p5 photo) ---
    # Only the index finger is up, but it's in the lower portion of the frame
    # (pointing forward/at camera, not near the face)
    if (fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]):
        return "pointing"
    
    # --- NO GESTURE DETECTED ---
    # If none of the above rules matched, return "none"
    return "none"


# =============================================================================
# HELPER FUNCTION: Draw Hand Landmarks
# =============================================================================

def draw_hand_landmarks(frame, landmarks, frame_width, frame_height):
    """
    Draw the 21 hand landmarks and their connections on the video frame.
    
    This manually draws green circles for each landmark point and green
    lines connecting them to visualize the hand skeleton.
    
    Args:
        frame: The video frame (NumPy array) to draw on.
        landmarks: A list of 21 MediaPipe NormalizedLandmark objects.
        frame_width: Width of the video frame in pixels.
        frame_height: Height of the video frame in pixels.
    """
    # Convert normalized landmark coordinates to pixel coordinates
    # MediaPipe gives values between 0.0 and 1.0; we multiply by frame size
    points = []
    for lm in landmarks:
        px = int(lm.x * frame_width)
        py = int(lm.y * frame_height)
        points.append((px, py))
    
    # Draw connections (lines between landmarks)
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start_idx],          # Start point
            points[end_idx],            # End point
            (0, 200, 0),                # Color: Green (BGR)
            2                           # Line thickness
        )
    
    # Draw landmark points (circles)
    for px, py in points:
        cv2.circle(
            frame,
            (px, py),                   # Center of the circle
            4,                          # Radius
            (0, 255, 0),                # Color: Bright green (BGR)
            cv2.FILLED                  # Fill the circle
        )


# =============================================================================
# HELPER FUNCTION: Draw Label
# =============================================================================

def draw_label(frame, text, position=(30, 50)):
    """
    Draw a styled text label on the video frame.
    
    This adds a dark background behind the text for better readability,
    then draws the text in white.
    
    Args:
        frame: The video frame (NumPy array) to draw on.
        text: The text string to display.
        position: Tuple (x, y) for the text position.
    """
    x, y = position
    
    # Calculate text size to create a background rectangle
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Draw a dark background rectangle behind the text
    # This makes the text easier to read on any background
    padding = 10
    cv2.rectangle(
        frame,
        (x - padding, y - text_height - padding),           # Top-left corner
        (x + text_width + padding, y + baseline + padding),  # Bottom-right corner
        (0, 0, 0),     # Color: Black
        cv2.FILLED     # Fill the rectangle
    )
    
    # Draw the text on top of the background
    cv2.putText(
        frame,
        text,
        (x, y),                        # Position
        font,                          # Font
        font_scale,                    # Font scale
        (255, 255, 255),               # Color: White (BGR)
        thickness,                     # Thickness
        cv2.LINE_AA                    # Anti-aliased text for smooth edges
    )


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """
    Main function that runs the Gesture Meme Detector application.
    
    Flow:
    1. Download the hand landmarker ML model (if not already downloaded).
    2. Load meme images from the images/ folder.
    3. Initialize the webcam using OpenCV.
    4. Set up MediaPipe HandLandmarker for hand landmark detection.
    5. In a loop:
       a. Capture a frame from the webcam.
       b. Detect hand landmarks using MediaPipe (ML model).
       c. Draw the landmarks on the frame.
       d. Classify the gesture using rule-based logic.
       e. Display the matching meme image next to the webcam feed.
    6. Press 'q' to quit.
    """
    
    print("=" * 60)
    print("  GESTURE MEME DETECTOR")
    print("  Press 'q' to quit the application")
    print("=" * 60)
    print()
    
    # --- Step 1: Download the ML model if needed ---
    download_model()
    print()
    
    # --- Step 2: Load meme images ---
    print("[INFO] Loading meme images...")
    meme_images = load_meme_images()
    
    # --- Step 3: Initialize the webcam ---
    print("[INFO] Opening webcam...")
    cap = cv2.VideoCapture(0)  # 0 = default webcam
    
    # Check if webcam opened successfully
    if not cap.isOpened():
        print("[ERROR] Could not open webcam!")
        print("        Make sure your webcam is connected and not used by another app.")
        sys.exit(1)
    
    # Set webcam resolution for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("[INFO] Webcam opened successfully!")
    print()
    
    # --- Step 4: Initialize MediaPipe HandLandmarker ---
    # MediaPipe HandLandmarker uses a PRE-TRAINED deep learning model to detect hands.
    # We do NOT train this model — it comes ready to use from Google.
    # The new MediaPipe Tasks API requires a model file and explicit options.
    
    # Import the MediaPipe Tasks API components
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    
    # Configure the hand detection model
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,  # VIDEO mode for processing frames
        num_hands=1,                           # Detect at most 1 hand (for simplicity)
        min_hand_detection_confidence=0.7,     # 70% confidence to detect a hand
        min_tracking_confidence=0.5,           # 50% confidence for tracking
    )
    
    # Create the hand landmarker instance
    landmarker = HandLandmarker.create_from_options(options)
    
    # Variable to track the current gesture (for smooth display)
    current_gesture = "none"
    
    # Frame counter for generating timestamps (required by VIDEO mode)
    frame_timestamp_ms = 0
    
    print("[INFO] Starting gesture detection loop...")
    print("[INFO] Show your hand to the camera and try different gestures!")
    print()
    
    # --- Step 5: Main loop ---
    while True:
        # 5a. Capture a frame from the webcam
        ret, frame = cap.read()
        
        # Check if frame was captured successfully
        if not ret or frame is None:
            print("[WARNING] Could not read frame from webcam. Retrying...")
            time.sleep(0.1)
            continue
        
        # Flip the frame horizontally (mirror effect)
        # This makes it more intuitive — your right hand appears on the right
        frame = cv2.flip(frame, 1)
        
        # Get frame dimensions
        frame_height, frame_width, _ = frame.shape
        
        # 5b. Convert the frame to RGB (MediaPipe requires RGB, OpenCV uses BGR)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Wrap the frame in a MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Process the frame with MediaPipe HandLandmarker
        # This is where the PRE-TRAINED ML MODEL runs to detect hand landmarks
        frame_timestamp_ms += 33  # ~30 FPS (33ms per frame)
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
        
        # 5c. Check if any hands were detected
        gesture_name = "none"  # Default: no gesture
        
        if result.hand_landmarks:
            # A hand was detected!
            # result.hand_landmarks is a list of hands, each containing 21 landmarks
            for hand_landmarks in result.hand_landmarks:
                
                # Draw the 21 hand landmarks and connections on the frame
                draw_hand_landmarks(frame, hand_landmarks, frame_width, frame_height)
                
                # 5d. Classify the gesture using our rule-based logic
                gesture_name = detect_gesture(hand_landmarks, frame_width, frame_height)
        
        # Update current gesture
        current_gesture = gesture_name
        
        # 5e. Draw the gesture label on the webcam frame
        # Create a user-friendly display name for the gesture
        gesture_display_names = {
            "mouth":     "Finger Near Mouth (p1)",
            "middle":    "Middle Finger (p2)",
            "head":      "Hands Near Head (p3)",
            "open_hand": "Open Hand (p4)",
            "pointing":  "Pointing Finger (p5)",
            "none":      "No Gesture Detected"
        }
        display_name = gesture_display_names.get(current_gesture, "Unknown")
        
        # Draw the label on the frame
        draw_label(frame, f"Gesture: {display_name}", position=(10, 40))
        
        # Add a small instruction label at the bottom
        draw_label(frame, "Press 'q' to quit", position=(10, frame_height - 20))
        
        # 5f. Get the matching meme image and resize it
        meme_image = meme_images.get(current_gesture, meme_images["none"])
        meme_resized = resize_image_to_match_height(meme_image, frame_height)
        
        # 5g. Combine webcam frame and meme image side by side
        # np.hstack joins two images horizontally
        combined = np.hstack((frame, meme_resized))
        
        # 5h. Display the combined image in a window
        cv2.imshow(WINDOW_NAME, combined)
        
        # 5i. Check for key press — 'q' quits the application
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            print("[INFO] Quitting application...")
            break
    
    # --- Step 6: Cleanup ---
    # Release the webcam and close all OpenCV windows
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    
    print("[INFO] Application closed. Goodbye!")


# =============================================================================
# ENTRY POINT
# =============================================================================

# This runs the main() function when you execute: python main.py
if __name__ == "__main__":
    main()
