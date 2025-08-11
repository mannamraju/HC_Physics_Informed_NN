"""
Physics-Informed Neural Network (PINN) for Seizure Prediction
Based on physiological relationships between glucose, sleep, diet, and seizure risk
"""

import tensorflow as tf
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

class SeizurePINN(tf.keras.Model):
    """
    Physics-Informed Neural Network for seizure prediction incorporating
    physiological constraints and domain knowledge
    """
    
    def __init__(self, input_dim: int = 8, hidden_layers: List[int] = [64, 32, 16], 
                 activation: str = 'tanh', dropout_rate: float = 0.2):
        super(SeizurePINN, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.dropout_rate = dropout_rate
        
        # Input normalization layer
        self.input_norm = tf.keras.layers.BatchNormalization()
        
        # Hidden layers
        self.dense_layers = []
        self.dropout_layers = []
        self.batch_norm_layers = []
        
        for units in hidden_layers:
            self.dense_layers.append(
                tf.keras.layers.Dense(units, activation=activation,
                                    kernel_regularizer=tf.keras.regularizers.l2(0.001))
            )
            self.dropout_layers.append(tf.keras.layers.Dropout(dropout_rate))
            self.batch_norm_layers.append(tf.keras.layers.BatchNormalization())
        
        # Output layers
        self.seizure_probability = tf.keras.layers.Dense(1, activation='sigmoid', name='seizure_prob')
        self.severity_prediction = tf.keras.layers.Dense(5, activation='softmax', name='severity')
        
        # Physics-informed constraint layers
        self.glucose_constraint = tf.keras.layers.Dense(1, activation='linear', name='glucose_physics')
        self.sleep_constraint = tf.keras.layers.Dense(1, activation='linear', name='sleep_physics')
        
    def call(self, inputs, training=None):
        """Forward pass with physics-informed constraints"""
        x = self.input_norm(inputs, training=training)
        
        # Extract individual features for physics constraints
        glucose = inputs[:, 0:1]  # Glucose level
        sleep_duration = inputs[:, 1:2]  # Sleep duration
        sleep_quality = inputs[:, 2:3]  # Sleep quality
        sodium = inputs[:, 3:4]  # Sodium level
        
        # Forward through hidden layers
        for i, (dense, dropout, batch_norm) in enumerate(
            zip(self.dense_layers, self.dropout_layers, self.batch_norm_layers)
        ):
            x = dense(x)
            x = batch_norm(x, training=training)
            x = dropout(x, training=training)
        
        # Primary outputs
        seizure_prob = self.seizure_probability(x)
        severity_pred = self.severity_prediction(x)
        
        # Physics-informed constraints
        glucose_physics = self.glucose_constraint(glucose)
        sleep_physics = self.sleep_constraint(
            tf.concat([sleep_duration, sleep_quality], axis=1)
        )
        
        return {
            'seizure_probability': seizure_prob,
            'severity': severity_pred,
            'glucose_physics': glucose_physics,
            'sleep_physics': sleep_physics
        }
    
    def physics_loss(self, inputs, outputs):
        """Calculate physics-informed loss terms"""
        glucose = inputs[:, 0:1]
        sleep_duration = inputs[:, 1:2]
        sleep_quality = inputs[:, 2:3]
        sodium = inputs[:, 3:4]
        
        seizure_prob = outputs['seizure_probability']
        
        # Physics constraint 1: Glucose homeostasis
        # Risk should increase for glucose < 70 mg/dL or > 180 mg/dL
        glucose_normalized = (glucose - 125.0) / 55.0  # Normalize around normal range
        glucose_risk = tf.nn.relu(tf.abs(glucose_normalized) - 1.0)  # Risk outside normal range
        glucose_physics_loss = tf.reduce_mean(
            tf.square(outputs['glucose_physics'] - glucose_risk)
        )
        
        # Physics constraint 2: Sleep-seizure relationship
        # Risk increases with sleep deprivation and poor quality
        sleep_risk = tf.nn.relu(6.0 - sleep_duration) / 6.0  # Normalized sleep deprivation
        sleep_quality_risk = tf.nn.relu(5.0 - sleep_quality) / 5.0  # Poor sleep quality
        combined_sleep_risk = (sleep_risk + sleep_quality_risk) / 2.0
        sleep_physics_loss = tf.reduce_mean(
            tf.square(outputs['sleep_physics'] - combined_sleep_risk)
        )
        
        # Physics constraint 3: Monotonicity constraints
        # Seizure probability should increase with risk factors
        glucose_gradient = tf.gradients(seizure_prob, glucose)[0]
        sleep_gradient = tf.gradients(seizure_prob, sleep_duration)[0]
        
        # Encourage proper gradient directions
        glucose_monotonicity_loss = tf.reduce_mean(
            tf.nn.relu(-glucose_gradient * tf.sign(glucose_normalized))
        )
        sleep_monotonicity_loss = tf.reduce_mean(tf.nn.relu(sleep_gradient))
        
        return {
            'glucose_physics': glucose_physics_loss,
            'sleep_physics': sleep_physics_loss,
            'glucose_monotonicity': glucose_monotonicity_loss,
            'sleep_monotonicity': sleep_monotonicity_loss
        }

class SeizurePINNTrainer:
    """Trainer class for the Seizure PINN model"""
    
    def __init__(self, model: SeizurePINN):
        self.model = model
        self.scaler = StandardScaler()
        self.history = {'loss': [], 'val_loss': [], 'physics_loss': []}
        
    def prepare_data(self, data_dict: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Prepare and preprocess data for training"""
        # Merge all dataframes
        glucose_df = data_dict['daily_glucose']
        sleep_df = data_dict['sleep_data']
        diet_df = data_dict['diet_data']
        seizure_df = data_dict['seizure_events']
        
        # Group by date and patient to get daily summaries
        daily_glucose = glucose_df.groupby(['patient_id', 'date']).agg({
            'glucose_mg_dl': ['mean', 'std', 'min', 'max']
        }).reset_index()
        daily_glucose.columns = ['patient_id', 'date', 'glucose_mean', 'glucose_std', 
                               'glucose_min', 'glucose_max']
        daily_glucose['glucose_std'] = daily_glucose['glucose_std'].fillna(0)
        
        # Merge all data
        merged_df = daily_glucose.merge(sleep_df, on=['patient_id', 'date'], how='inner')
        merged_df = merged_df.merge(diet_df, on=['patient_id', 'date'], how='inner')
        merged_df = merged_df.merge(seizure_df, on=['patient_id', 'date'], how='inner')
        
        # Select features
        feature_columns = [
            'glucose_mean', 'sleep_duration_hours', 'sleep_quality_score',
            'sodium_mg', 'carbohydrate_grams', 'meal_regularity_score',
            'water_glasses', 'glucose_std'
        ]
        
        X = merged_df[feature_columns].values
        y_seizure = merged_df['seizure_occurred'].values
        y_severity = merged_df['severity'].values
        
        # Handle missing values
        X = np.nan_to_num(X, nan=0.0)
        
        return X, y_seizure, y_severity
    
    def compile_model(self, learning_rate: float = 0.001):
        """Compile the model with custom loss function"""
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        # Custom loss function combining prediction and physics losses
        def combined_loss(y_true, y_pred):
            return self.calculate_total_loss(y_true, y_pred)
        
        self.model.compile(
            optimizer=optimizer,
            loss={
                'seizure_probability': 'binary_crossentropy',
                'severity': 'sparse_categorical_crossentropy'
            },
            metrics={
                'seizure_probability': ['accuracy', 'precision', 'recall'],
                'severity': ['accuracy']
            },
            loss_weights={
                'seizure_probability': 1.0,
                'severity': 0.5
            }
        )
    
    def calculate_total_loss(self, y_true, y_pred):
        """Calculate total loss including physics constraints"""
        # This is a placeholder - actual implementation would be in custom training loop
        return tf.keras.losses.binary_crossentropy(y_true, y_pred)
    
    def train_model(self, X: np.ndarray, y_seizure: np.ndarray, y_severity: np.ndarray,
                   epochs: int = 100, batch_size: int = 32, validation_split: float = 0.2,
                   physics_weight: float = 0.1):
        """Train the model with physics-informed loss"""
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_val, y_seizure_train, y_seizure_val, y_severity_train, y_severity_val = \
            train_test_split(X_scaled, y_seizure, y_severity, test_size=validation_split, 
                           random_state=42, stratify=y_seizure)
        
        # Custom training loop for physics-informed loss
        train_dataset = tf.data.Dataset.from_tensor_slices((
            X_train.astype(np.float32),
            {'seizure_probability': y_seizure_train.astype(np.float32),
             'severity': y_severity_train.astype(np.int32)}
        )).batch(batch_size)
        
        val_dataset = tf.data.Dataset.from_tensor_slices((
            X_val.astype(np.float32),
            {'seizure_probability': y_seizure_val.astype(np.float32),
             'severity': y_severity_val.astype(np.int32)}
        )).batch(batch_size)
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        
        # Training loop
        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_physics_loss = 0.0
            num_batches = 0
            
            for batch_x, batch_y in train_dataset:
                with tf.GradientTape() as tape:
                    # Forward pass
                    outputs = self.model(batch_x, training=True)
                    
                    # Prediction losses
                    seizure_loss = tf.keras.losses.binary_crossentropy(
                        batch_y['seizure_probability'], outputs['seizure_probability']
                    )
                    seizure_loss = tf.reduce_mean(seizure_loss)
                    
                    severity_loss = tf.keras.losses.sparse_categorical_crossentropy(
                        batch_y['severity'], outputs['severity']
                    )
                    severity_loss = tf.reduce_mean(severity_loss)
                    
                    # Physics losses
                    physics_losses = self.model.physics_loss(batch_x, outputs)
                    total_physics_loss = sum(physics_losses.values())
                    
                    # Combined loss
                    total_loss = seizure_loss + 0.5 * severity_loss + physics_weight * total_physics_loss
                
                # Backward pass
                gradients = tape.gradient(total_loss, self.model.trainable_variables)
                optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
                
                epoch_loss += total_loss
                epoch_physics_loss += total_physics_loss
                num_batches += 1
            
            # Validation
            val_loss = self.evaluate_model(val_dataset)
            
            # Store history
            avg_loss = epoch_loss / num_batches
            avg_physics_loss = epoch_physics_loss / num_batches
            
            self.history['loss'].append(float(avg_loss))
            self.history['val_loss'].append(float(val_loss))
            self.history['physics_loss'].append(float(avg_physics_loss))
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Loss={avg_loss:.4f}, Val_Loss={val_loss:.4f}, "
                      f"Physics_Loss={avg_physics_loss:.4f}")
        
        return self.history
    
    def evaluate_model(self, dataset):
        """Evaluate model on validation data"""
        total_loss = 0.0
        num_batches = 0
        
        for batch_x, batch_y in dataset:
            outputs = self.model(batch_x, training=False)
            
            seizure_loss = tf.keras.losses.binary_crossentropy(
                batch_y['seizure_probability'], outputs['seizure_probability']
            )
            total_loss += tf.reduce_mean(seizure_loss)
            num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def predict(self, X: np.ndarray) -> Dict:
        """Make predictions on new data"""
        X_scaled = self.scaler.transform(X)
        outputs = self.model(X_scaled.astype(np.float32), training=False)
        
        return {
            'seizure_probability': outputs['seizure_probability'].numpy(),
            'severity_prediction': outputs['severity'].numpy(),
            'glucose_physics': outputs['glucose_physics'].numpy(),
            'sleep_physics': outputs['sleep_physics'].numpy()
        }
    
    def plot_training_history(self):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curves
        axes[0].plot(self.history['loss'], label='Training Loss')
        axes[0].plot(self.history['val_loss'], label='Validation Loss')
        axes[0].plot(self.history['physics_loss'], label='Physics Loss')
        axes[0].set_title('Training History')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Physics loss
        axes[1].plot(self.history['physics_loss'])
        axes[1].set_title('Physics-Informed Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Physics Loss')
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def generate_model_interpretation(self, X: np.ndarray, feature_names: List[str]):
        """Generate model interpretation and feature importance"""
        predictions = self.predict(X)
        
        # Calculate feature importance using gradient-based method
        X_scaled = self.scaler.transform(X)
        X_tensor = tf.constant(X_scaled.astype(np.float32))
        
        with tf.GradientTape() as tape:
            tape.watch(X_tensor)
            outputs = self.model(X_tensor, training=False)
            seizure_prob = outputs['seizure_probability']
        
        gradients = tape.gradient(seizure_prob, X_tensor)
        feature_importance = tf.reduce_mean(tf.abs(gradients), axis=0).numpy()
        
        # Create interpretation plot
        plt.figure(figsize=(12, 6))
        
        # Feature importance
        plt.subplot(1, 2, 1)
        indices = np.argsort(feature_importance)[::-1]
        plt.bar(range(len(feature_importance)), feature_importance[indices])
        plt.xticks(range(len(feature_importance)), 
                  [feature_names[i] for i in indices], rotation=45)
        plt.title('Feature Importance (Gradient-based)')
        plt.ylabel('Importance Score')
        
        # Prediction distribution
        plt.subplot(1, 2, 2)
        plt.hist(predictions['seizure_probability'], bins=30, alpha=0.7)
        plt.title('Seizure Probability Distribution')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        
        plt.tight_layout()
        plt.show()
        
        return feature_importance, predictions

if __name__ == "__main__":
    # Example usage
    print("Physics-Informed Neural Network for Seizure Prediction")
    print("This module provides PINN implementation with physiological constraints")
