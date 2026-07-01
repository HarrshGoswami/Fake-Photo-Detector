import os
import glob
import time
import cv2
import numpy as np
from predict import predict

def evaluate():
    real_images = glob.glob("real/*.jpg")
    screen_images = glob.glob("screen/*.jpg")
    
    if not real_images or not screen_images:
        print("Error: Could not find dataset folders 'real/' and 'screen/'. Please make sure they are in the working directory.")
        return
        
    print(f"Evaluating {len(real_images)} real images and {len(screen_images)} screen images...")
    
    y_true = []
    y_pred = []
    latencies = []
    
    # Process real images
    for img_path in real_images:
        start_time = time.perf_counter()
        score = predict(img_path)
        end_time = time.perf_counter()
        latencies.append((end_time - start_time) * 1000)
        
        y_true.append(0)
        y_pred.append(score)
        
    # Process screen images
    for img_path in screen_images:
        start_time = time.perf_counter()
        score = predict(img_path)
        end_time = time.perf_counter()
        latencies.append((end_time - start_time) * 1000)
        
        y_true.append(1)
        y_pred.append(score)
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Binary predictions (threshold = 0.5)
    y_pred_bin = (y_pred >= 0.5).astype(int)
    
    # Calculate performance metrics
    accuracy = np.mean(y_true == y_pred_bin)
    tp = np.sum((y_true == 1) & (y_pred_bin == 1))
    tn = np.sum((y_true == 0) & (y_pred_bin == 0))
    fp = np.sum((y_true == 0) & (y_pred_bin == 1))
    fn = np.sum((y_true == 1) & (y_pred_bin == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    print("\n--- Model Performance Summary ---")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}")
    print(f"Average Latency: {np.mean(latencies):.2f} ms per image")
    print(f"Median Latency:  {np.median(latencies):.2f} ms per image")
    print(f"Max Latency:     {np.max(latencies):.2f} ms")
    
    # --- Robustness/Size Sensitivity Verification ---
    print("\n--- Robustness Verification ---")
    test_real = real_images[0]
    test_screen = screen_images[0]
    
    # Case 1: Downscale a real image to 300x300 and verify it remains classified as 'Real'
    img_real = cv2.imread(test_real)
    img_real_small = cv2.resize(img_real, (300, 300), interpolation=cv2.INTER_LINEAR)
    temp_real_path = "temp_real_small.jpg"
    cv2.imwrite(temp_real_path, img_real_small)
    
    real_small_score = predict(temp_real_path)
    if os.path.exists(temp_real_path):
        os.remove(temp_real_path)
        
    print(f"Original Real Image ({test_real}) score: {predict(test_real):.4f}")
    print(f"Downscaled Real Image (300x300) score: {real_small_score:.4f}")
    
    # Case 2: Upscale a screen image to 800x800 and verify it remains classified as 'Screen'
    img_screen = cv2.imread(test_screen)
    img_screen_large = cv2.resize(img_screen, (800, 800), interpolation=cv2.INTER_LINEAR)
    temp_screen_path = "temp_screen_large.jpg"
    cv2.imwrite(temp_screen_path, img_screen_large)
    
    screen_large_score = predict(temp_screen_path)
    if os.path.exists(temp_screen_path):
        os.remove(temp_screen_path)
        
    print(f"Original Screen Image ({test_screen}) score: {predict(test_screen):.4f}")
    print(f"Upscaled Screen Image (800x800) score: {screen_large_score:.4f}")
    
    if real_small_score < 0.5 and screen_large_score >= 0.5:
        print("\n[SUCCESS] The model is robust to image resizing! No size bias detected.")
    else:
        print("\n[WARNING] The model is sensitive to image size. Check features.")

if __name__ == "__main__":
    evaluate()
