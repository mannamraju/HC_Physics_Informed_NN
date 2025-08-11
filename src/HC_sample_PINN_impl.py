import tensorflow as tf
import numpy as np

# Define the neural network model
class PINN(tf.keras.Model):
    def __init__(self):
        super(PINN, self).__init__()
        self.dense1 = tf.keras.layers.Dense(20, activation='tanh')
        self.dense2 = tf.keras.layers.Dense(20, activation='tanh')
        self.dense3 = tf.keras.layers.Dense(1, activation=None)

    def call(self, x):
        x = self.dense1(x)
        x = self.dense2(x)
        return self.dense3(x)

# Define the loss function
def loss_fn(model, x, y_true):
    with tf.GradientTape() as tape:
        y_pred = model(x)
        residual = y_pred - y_true
        loss = tf.reduce_mean(tf.square(residual))
    return loss

# Generate some training data
x_train = np.linspace(0, 1, 100)[:, None]
y_train = np.sin(2 * np.pi * x_train)

# Create and train the model
model = PINN()
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

print("🚀 Starting PINN training...")
print(f"📊 Training data: {len(x_train)} samples")
print(f"🎯 Target function: sin(2πx)")

for epoch in range(1000):
    with tf.GradientTape() as tape:
        loss = loss_fn(model, x_train, y_train)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    
    # Print progress every 100 epochs
    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1:4d}/1000 | Loss: {loss:.6f}")

# Predict and plot the results
import matplotlib.pyplot as plt

print("Training completed! Creating predictions and visualization...")

# Make predictions
y_pred = model(x_train)

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(x_train, y_train, 'b-', linewidth=2, label='True Function: sin(2πx)')
plt.plot(x_train, y_pred, 'r--', linewidth=2, label='PINN Prediction')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Physics-Informed Neural Network: Sine Function Approximation')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Print final statistics
final_loss = loss_fn(model, x_train, y_train)
mse = tf.reduce_mean(tf.square(y_pred - y_train))
print(f"\n📊 Training Results:")
print(f"   Final Loss: {final_loss:.6f}")
print(f"   Mean Squared Error: {mse:.6f}")
print(f"   Max Absolute Error: {tf.reduce_max(tf.abs(y_pred - y_train)):.6f}")
print("✅ PINN training completed successfully!")