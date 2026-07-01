"""
Spot the Fake Photo - Desktop OpenCV Live Demo

Usage:
    python live_demo_opencv.py
Press 'q' to quit the demo.
"""

import time
import os
import cv2
import numpy as np
from predict import predict

def main():
    print("Initializing webcam via OpenCV...")
    # Open default webcam (0)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam. If you have another camera, try changing Cap(0) to Cap(1) or Cap(2) in the script.")
        return
        
    # Set camera resolution (standard 640x480 for fast processing)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\n---------------------------------------------------------")
    print("Live Demo Running!")
    print(" - Press 'q' on the OpenCV window to exit.")
    print("---------------------------------------------------------")
    
    temp_path = "live_temp_frame.jpg"
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break
            
        # Write temporary frame to disk so predict.py can read it
        cv2.imwrite(temp_path, frame)
        
        # Run prediction
        start_time = time.perf_counter()
        score = predict(temp_path)
        latency = (time.perf_counter() - start_time) * 1000
        
        # Determine label and color (Green for Real, Red for Screen/Fraud)
        if score >= 0.5:
            label = f"FRAUD DETECTED (Screen) - Score: {score:.2f}"
            color = (0, 0, 255) # Red in BGR
        else:
            label = f"LIVENESS CONFIRMED (Real) - Score: {score:.2f}"
            color = (0, 255, 0) # Green in BGR
            
        # Draw a border frame on the live window corresponding to verdict
        h, w, _ = frame.shape
        cv2.rectangle(frame, (10, 10), (w - 10, h - 10), color, 3)
        
        # Put prediction text on frame
        cv2.putText(
            frame, 
            label, 
            (20, 45), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            color, 
            2, 
            cv2.LINE_AA
        )
        
        # Put latency text on frame
        cv2.putText(
            frame, 
            f"Latency: {latency:.1f} ms", 
            (20, h - 25), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.5, 
            (255, 255, 255), 
            1, 
            cv2.LINE_AA
        )
        
        # Display the frame
        cv2.imshow("Fake Photo Detector - Live Demo", frame)
        
        # Check for 'q' key to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    if os.path.exists(temp_path):
        os.remove(temp_path)
    print("Demo exited successfully.")

if __name__ == "__main__":
    main()
