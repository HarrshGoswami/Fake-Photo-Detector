import os
import base64
import tempfile
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from predict import predict

app = Flask(__name__, static_folder='.', static_url_path='')

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/predict', methods=['POST'])
def handle_predict():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Extract base64 image data (removes data:image/jpeg;base64 prefix if present)
        img_data_b64 = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes = base64.b64decode(img_data_b64)
        
        # Save bytes to temporary file so predict.py can read it directly
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
            temp_file.write(img_bytes)
            temp_path = temp_file.name
            
        try:
            score = predict(temp_path)
            
            print("\n--- Live Prediction Debug Info ---")
            print(f"File: {temp_path}")
            print(f"Score (Probability):       {score:.4f}")
            
            # Save a copy in captured/ for debugging
            os.makedirs('captured', exist_ok=True)
            import time
            timestamp = int(time.time() * 1000)
            captured_path = f"captured/img_{timestamp}_{score:.4f}.jpg"
            with open(captured_path, 'wb') as f:
                f.write(img_bytes)
            
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
        return jsonify({
            'score': score,
            'label': 'Screen Recapture' if score >= 0.5 else 'Real Photo'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting liveness detector web server on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=True)
