"""
Spot the Fake Photo - Screen Recapture Detector (Domain-Adapted Version)

Usage:
    python predict.py some_image.jpg
Prints ONE number from 0 to 1:
    0 = real photo,  1 = photo of a screen (recapture / fraud)
"""

import sys
import os
import cv2
import numpy as np

# Model Parameters (Domain-Adapted for Webcam Noise/Blur and training set)
SCALER_MEAN = np.array([
    6.567602284749349, 0.7684357990821202, 9.690981043709648, 0.4894111635784308, 
    0.6038746866914961, 63.54953937530517, 38.507069600952995, 0.06791011344951887, 
    0.04967630768660456, 0.008269352675415575, 0.07759022739353694, 0.002374001961369585, 
    0.0010225714895770782, 0.005361030130976966, 0.08112948735555013, 0.09454157802586755, 
    0.016182032328409455, 0.0033789206344711905, 0.01990574260837295, 0.06242069179813067, 
    0.009699574969514894, 0.09266357701789174, 0.40787479024794365
], dtype=np.float32)

SCALER_SCALE = np.array([
    1.1757687136388855, 0.06681923089826615, 1.8919126376585644, 0.26506841402609477, 
    0.012406479724694917, 36.355201454678905, 16.066413819472757, 0.03845623427251471, 
    0.01773871861613463, 0.012076050997068063, 0.027867835399855444, 0.0030658598042021356, 
    0.0013957253943745768, 0.005227891578984127, 0.020237942230371175, 0.039944945474018376, 
    0.005990771561943721, 0.0027162467139306497, 0.007157591480975701, 0.02116563614550155, 
    0.010732762328387225, 0.0306327379953555, 0.11610865352093801
], dtype=np.float32)

MODEL_COEF = np.array([
    -1.8822120222932144, -0.35580542675315874, 0.47670547123135276, 2.448701913504963, 
    -1.3893792235291254, -0.6069420818443584, 1.206053428784717, 0.21720413488322937, 
    -0.737468401398441, -0.4102084456312444, 0.5631027506960964, -0.3819036951545064, 
    0.3512279075172482, -0.04632560523633916, 1.033388373278335, -0.08764346257086525, 
    -0.6254749839049811, 0.4888367311929849, -0.4712906226659172, 0.8557242241219295, 
    0.04109841294557472, -0.548712714158294, -0.158916497372617
], dtype=np.float32)

MODEL_INTERCEPT = 0.007263635314394932

def compute_lbp(gray):
    h, w = gray.shape
    lbp = np.zeros((h-2, w-2), dtype=np.uint8)
    offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, 1), (1, 1), (1, 0),
        (1, -1), (0, -1)
    ]
    center = gray[1:-1, 1:-1]
    for i, (dy, dx) in enumerate(offsets):
        neighbor = gray[1+dy : 1+dy+h-2, 1+dx : 1+dx+w-2]
        mask = (neighbor >= center).astype(np.uint8)
        lbp += mask * (1 << i)
    return lbp

def extract_features(img_path):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise ValueError("Could not read image")
    
    h, w, c = img_bgr.shape
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 1. Bilateral filter to smooth noise but preserve grid/bezel edges
    gray_filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # 2. Scale-invariant Crop
    C = min(h, w)
    top = (h - C) // 2
    left = (w - C) // 2
    crop = gray_filtered[top:top+C, left:left+C]
    
    # 3. Laplacian FFT
    crop_lap = cv2.Laplacian(crop, cv2.CV_32F)
    f = np.fft.fft2(crop_lap)
    fshift = np.fft.fftshift(f)
    mag = np.log(np.abs(fshift) + 1)
    
    cy, cx = C // 2, C // 2
    y_idx, x_idx = np.ogrid[:C, :C]
    dist = np.sqrt((x_idx - cx)**2 + (y_idx - cy)**2)
    
    r_min = 0.08 * C
    r_max = 0.45 * C
    hf_mask = (dist >= r_min) & (dist <= r_max)
    
    hf_vals = mag[hf_mask]
    mean_val = np.mean(hf_vals)
    std_val = np.std(hf_vals)
    max_val = np.max(hf_vals)
    peak_ratio = (max_val - mean_val) / (mean_val + 1e-5)
    total_energy = np.sum(mag)
    hf_energy = np.sum(hf_vals)
    energy_ratio = hf_energy / (total_energy + 1e-5)
    
    # 4. LBP on 256x256 crop
    crop_256 = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
    lbp = compute_lbp(crop_256)
    lbp_binned = lbp // 16
    lbp_hist, _ = np.histogram(lbp_binned, bins=16, range=(0, 16))
    lbp_hist = lbp_hist.astype(np.float32) / (lbp_hist.sum() + 1e-5)
    
    # 5. Color features (Saturation only)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, s_chan, _ = cv2.split(hsv)
    s_mean, s_std = np.mean(s_chan), np.std(s_chan)
    
    features = [
        mean_val, std_val, max_val, peak_ratio, energy_ratio,
        s_mean, s_std
    ] + list(lbp_hist)
    
    return np.array(features, dtype=np.float32)

def predict(image_path: str) -> float:
    """
    Given an image path, extracts domain-adapted features and outputs the fraud probability.
    """
    try:
        feats = extract_features(image_path)
        # Standardize features
        feats_scaled = (feats - SCALER_MEAN) / SCALER_SCALE
        
        # Logistic Regression decision boundary
        z = np.dot(MODEL_COEF, feats_scaled) + MODEL_INTERCEPT
        probability = 1.0 / (1.0 + np.exp(-z))
        return float(probability)
    except Exception as e:
        return 0.5

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
        
    try:
        score = predict(sys.argv[1])
        print(f"{score:.4f}")
    except Exception as e:
        print("0.5000")
