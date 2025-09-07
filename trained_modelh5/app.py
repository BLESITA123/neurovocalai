import os
import numpy as np
import librosa
import joblib
import tensorflow as tf
import parselmouth
import logging
from flask import Flask, request, render_template, jsonify
from parselmouth.praat import call
from pydub import AudioSegment
from io import BytesIO

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)

# Function to load models
def load_models():
    """Loads all necessary models and objects from disk."""
    global crnn_model, rf_model, scaler, label_encoder, rf_feature_cols
    try:
        crnn_model = tf.keras.models.load_model('crnn_model.h5')
        rf_model = joblib.load('random_forest_model.joblib')
        scaler = joblib.load('audio_scaler.joblib')
        label_encoder = joblib.load('label_encoder.joblib')
        rf_feature_cols = joblib.load('rf_feature_columns.joblib')
        app.logger.info("All models loaded successfully.")
    except Exception as e:
        app.logger.critical(f"Fatal error: Could not load models. {e}")

# Load models on application startup
with app.app_context():
    load_models()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles audio file upload, feature extraction, and prediction."""
    if 'crnn_model' not in globals() or crnn_model is None:
        app.logger.error("A request was made, but models are not loaded.")
        return jsonify({'error': 'Models are not loaded, please check server logs'}), 500
    
    if 'audio' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        # --- In-Memory File Processing ---
        audio_buffer = BytesIO(file.read())
        sound = AudioSegment.from_file(audio_buffer)
        wav_buffer = BytesIO()
        sound.export(wav_buffer, format='wav')
        wav_buffer.seek(0)

        # --- Feature extraction for Random Forest ---
        y, sr = librosa.load(wav_buffer, sr=44100)
        
        # Create the Parselmouth sound object from the NumPy array loaded by Librosa
        sound_obj = parselmouth.Sound(y, sampling_frequency=sr)
        
        features = {}
        try:
            # Acoustic features using Parselmouth
            pp = call(sound_obj, "To PointProcess (periodic, cc)", 75, 500)
            features['jitter_local'] = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
            features['shimmer_local'] = call([sound_obj, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
            harmonicity = call(sound_obj, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
            features['hnr'] = call(harmonicity, "Get mean", 0, 0)
            pitch = sound_obj.to_pitch()
            intensity = sound_obj.to_intensity()
            features['mean_f0'] = call(pitch, "Get mean", 0, 0, "Hertz")
            features['std_f0'] = call(pitch, "Get standard deviation", 0, 0, "Hertz")
            features['mean_intensity'] = call(intensity, "Get mean", 0, 0, "energy")
        except Exception as praat_error:
            app.logger.warning(f"Praat feature extraction failed: {praat_error}. Defaulting acoustic features to 0.")
            features.update({'jitter_local':0, 'shimmer_local':0, 'hnr':0,
                            'mean_f0':0, 'std_f0':0, 'mean_intensity':0})
            
        # MFCC and spectral features
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i in range(13):
            features[f'mfcc_{i+1}_mean'] = np.mean(mfccs[i])
            features[f'mfactc_{i+1}_std'] = np.std(mfccs[i])
        features['spectral_centroid'] = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        features['spectral_rolloff'] = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        
        for col in rf_feature_cols:
            features.setdefault(col, 0)
        
        X_rf = scaler.transform([np.array([features[col] for col in rf_feature_cols])])
        rf_probs = rf_model.predict_proba(X_rf)[0]

        # --- Spectrogram for CRNN ---
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        max_len = 250
        if mel_spec_db.shape[1] > max_len:
            mel_spec_db = mel_spec_db[:, :max_len]
        else:
            pad_width = max_len - mel_spec_db.shape[1]
            mel_spec_db = np.pad(mel_spec_db, ((0,0),(0,pad_width)), mode='constant')
        
        X_crnn = np.expand_dims(mel_spec_db, axis=(0, 3))
        crnn_probs = crnn_model.predict(X_crnn)[0]

        # --- Ensemble and return result ---
        ensemble_probs = (rf_probs + crnn_probs) / 2.0
        pred_idx = int(np.argmax(ensemble_probs))
        pred_label = label_encoder.inverse_transform([pred_idx])[0]
        confidence = float(ensemble_probs[pred_idx])
        
        class_labels = label_encoder.classes_.tolist()
        probs_dict = {class_labels[i]: float(ensemble_probs[i]) for i in range(len(class_labels))}
        
        return jsonify({
            'label': pred_label,
            'confidence': confidence,
            'probs': probs_dict
        })

    except Exception as e:
        app.logger.error(f"An unexpected error occurred during prediction: {e}")
        return jsonify({'error': 'Failed to process the audio file.'}), 500

if __name__ == '__main__':
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
    