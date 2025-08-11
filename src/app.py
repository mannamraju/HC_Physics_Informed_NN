"""
Flask API for Seizure Prediction using Physics-Informed Neural Network
Deployment-ready API for Azure App Service
"""

from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf
import joblib
import json
import os
from datetime import datetime
import logging
from azure.storage.blob import BlobServiceClient
from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient

# Import custom modules
import sys
sys.path.append('src')
from seizure_pinn import SeizurePINN, SeizurePINNTrainer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Global variables for model and scaler
model = None
scaler = None
feature_columns = None
trainer = None

def load_model():
    """Load the trained PINN model and preprocessing components"""
    global model, scaler, feature_columns, trainer
    
    try:
        # Load model metadata
        with open('models/seizure_pinn_model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        feature_columns = metadata['feature_columns']
        model_arch = metadata['model_architecture']
        
        # Create model with same architecture
        model = SeizurePINN(
            input_dim=model_arch['input_dim'],
            hidden_layers=model_arch['hidden_layers'],
            activation=model_arch['activation'],
            dropout_rate=model_arch['dropout_rate']
        )
        
        # Build model with correct input shape
        dummy_input = tf.zeros((1, model_arch['input_dim']))
        model(dummy_input)
        
        # Load weights
        model.load_weights('models/seizure_pinn_model_weights')
        
        # Load scaler
        scaler = joblib.load('models/seizure_pinn_model_scaler.pkl')
        
        # Create trainer for prediction interface
        trainer = SeizurePINNTrainer(model)
        trainer.scaler = scaler
        
        logger.info("Model loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

def predict_seizure_risk(glucose_mean, sleep_duration, sleep_quality, sodium_mg, 
                        carbohydrate_grams, meal_regularity, water_glasses, glucose_std):
    """
    Predict seizure risk for a patient based on their health metrics.
    """
    try:
        # Prepare input
        input_data = np.array([[glucose_mean, sleep_duration, sleep_quality, sodium_mg,
                               carbohydrate_grams, meal_regularity, water_glasses, glucose_std]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = trainer.predict(input_scaled)
        seizure_prob = float(prediction['seizure_probability'][0, 0])
        
        # Determine risk level
        if seizure_prob > 0.7:
            risk_level = "HIGH"
            recommendation = "Immediate medical attention recommended. Monitor glucose closely."
        elif seizure_prob > 0.3:
            risk_level = "MEDIUM"
            recommendation = "Increased monitoring advised. Consider lifestyle adjustments."
        else:
            risk_level = "LOW"
            recommendation = "Continue current health management plan."
        
        return {
            'seizure_probability': round(seizure_prob, 4),
            'risk_level': risk_level,
            'recommendation': recommendation,
            'severity_prediction': [round(x, 4) for x in prediction['severity_prediction'][0].tolist()],
            'physics_constraints': {
                'glucose_physics': float(prediction['glucose_physics'][0, 0]),
                'sleep_physics': float(prediction['sleep_physics'][0, 0])
            }
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise

@app.route('/', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Main prediction endpoint"""
    try:
        # Validate model is loaded
        if model is None or scaler is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get request data
        data = request.get_json()
        
        # Validate required fields
        required_fields = [
            'glucose_mean', 'sleep_duration_hours', 'sleep_quality_score',
            'sodium_mg', 'carbohydrate_grams', 'meal_regularity_score',
            'water_glasses', 'glucose_std'
        ]
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Extract values
        glucose_mean = float(data['glucose_mean'])
        sleep_duration = float(data['sleep_duration_hours'])
        sleep_quality = float(data['sleep_quality_score'])
        sodium_mg = float(data['sodium_mg'])
        carbohydrate_grams = float(data['carbohydrate_grams'])
        meal_regularity = float(data['meal_regularity_score'])
        water_glasses = float(data['water_glasses'])
        glucose_std = float(data['glucose_std'])
        
        # Validate ranges
        if not (50 <= glucose_mean <= 400):
            return jsonify({'error': 'Glucose level out of valid range (50-400 mg/dL)'}), 400
        if not (0 <= sleep_duration <= 24):
            return jsonify({'error': 'Sleep duration out of valid range (0-24 hours)'}), 400
        if not (1 <= sleep_quality <= 10):
            return jsonify({'error': 'Sleep quality out of valid range (1-10)'}), 400
        
        # Make prediction
        result = predict_seizure_risk(
            glucose_mean, sleep_duration, sleep_quality, sodium_mg,
            carbohydrate_grams, meal_regularity, water_glasses, glucose_std
        )
        
        # Add metadata
        result['timestamp'] = datetime.now().isoformat()
        result['model_version'] = '1.0.0'
        result['patient_id'] = data.get('patient_id', 'unknown')
        
        logger.info(f"Prediction made for patient {result['patient_id']}: {result['risk_level']}")
        
        return jsonify(result)
        
    except ValueError as e:
        return jsonify({'error': f'Invalid input values: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction endpoint for multiple patients"""
    try:
        # Validate model is loaded
        if model is None or scaler is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get request data
        data = request.get_json()
        
        if 'patients' not in data:
            return jsonify({'error': 'Missing patients array'}), 400
        
        patients = data['patients']
        if not isinstance(patients, list):
            return jsonify({'error': 'Patients must be an array'}), 400
        
        if len(patients) > 100:
            return jsonify({'error': 'Maximum 100 patients per batch request'}), 400
        
        results = []
        
        for i, patient_data in enumerate(patients):
            try:
                # Validate patient data
                required_fields = [
                    'glucose_mean', 'sleep_duration_hours', 'sleep_quality_score',
                    'sodium_mg', 'carbohydrate_grams', 'meal_regularity_score',
                    'water_glasses', 'glucose_std'
                ]
                
                for field in required_fields:
                    if field not in patient_data:
                        results.append({'error': f'Patient {i}: Missing field {field}'})
                        continue
                
                # Make prediction
                result = predict_seizure_risk(
                    float(patient_data['glucose_mean']),
                    float(patient_data['sleep_duration_hours']),
                    float(patient_data['sleep_quality_score']),
                    float(patient_data['sodium_mg']),
                    float(patient_data['carbohydrate_grams']),
                    float(patient_data['meal_regularity_score']),
                    float(patient_data['water_glasses']),
                    float(patient_data['glucose_std'])
                )
                
                result['patient_id'] = patient_data.get('patient_id', f'patient_{i}')
                results.append(result)
                
            except Exception as e:
                results.append({'error': f'Patient {i}: {str(e)}'})
        
        return jsonify({
            'results': results,
            'timestamp': datetime.now().isoformat(),
            'total_patients': len(patients),
            'successful_predictions': len([r for r in results if 'error' not in r])
        })
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get model information and metadata"""
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Load metadata
        with open('models/seizure_pinn_model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        return jsonify({
            'model_type': 'Physics-Informed Neural Network (PINN)',
            'version': '1.0.0',
            'feature_columns': metadata['feature_columns'],
            'model_architecture': metadata['model_architecture'],
            'training_metrics': metadata['training_metrics'],
            'deployment_date': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Model info error: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Load model on startup
    logger.info("Starting seizure prediction API...")
    
    if load_model():
        logger.info("Model loaded successfully, starting server...")
        app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)
    else:
        logger.error("Failed to load model, exiting...")
        exit(1)
