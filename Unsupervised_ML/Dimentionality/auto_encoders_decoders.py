
# ============================================================
# AUTOENCODER FOR DIMENSIONALITY REDUCTION
# Dataset: MNIST Handwritten Digits
# Original Dimensions: 784
# Reduced Dimensions: 32
# ============================================================

# 1. Import Libraries
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense


# ============================================================
# 2. Load MNIST Dataset
# ============================================================

(X_train, y_train), (X_test, y_test) = mnist.load_data()

print("Original Training Shape:", X_train.shape)
print("Original Testing Shape:", X_test.shape)


# ============================================================
# 3. Preprocessing
# ============================================================

# Normalize pixel values between 0 and 1
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Flatten images from 28x28 into 784 features
X_train = X_train.reshape(-1, 784)
X_test = X_test.reshape(-1, 784)

print("\nAfter Flattening:")
print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ============================================================
# 4. Build Encoder
# ============================================================

# Input layer: 784 features
input_layer = Input(shape=(784,))

# Encoder hidden layers
encoded = Dense(128, activation='relu')(input_layer)
encoded = Dense(64, activation='relu')(encoded)

# Latent Space: 32 compressed features
latent = Dense(32, activation='relu')(encoded)


# ============================================================
# 5. Build Decoder
# ============================================================

# Decoder hidden layers
decoded = Dense(64, activation='relu')(latent)
decoded = Dense(128, activation='relu')(decoded)

# Reconstructed output: 784 features
output_layer = Dense(784, activation='sigmoid')(decoded)


# ============================================================
# 6. Create Complete Autoencoder
# ============================================================

autoencoder = Model(
    inputs=input_layer,
    outputs=output_layer
)

# Compile the model
autoencoder.compile(
    optimizer='adam',
    loss='mse'
)

# Display architecture
autoencoder.summary()


# ============================================================
# 7. Train Autoencoder
# ============================================================

history = autoencoder.fit(
    X_train,
    X_train,
    epochs=20,
    batch_size=256,
    shuffle=True,
    validation_data=(X_test, X_test)
)


# ============================================================
# 8. Extract Compressed Representations
# ============================================================

# Create Encoder model separately
encoder = Model(
    inputs=input_layer,
    outputs=latent
)

# Transform original data into compressed features
X_train_encoded = encoder.predict(X_train)
X_test_encoded = encoder.predict(X_test)

print("\nDimensionality Reduction Results:")
print("Original Training Shape:", X_train.shape)
print("Compressed Training Shape:", X_train_encoded.shape)

print("Original Testing Shape:", X_test.shape)
print("Compressed Testing Shape:", X_test_encoded.shape)


# ============================================================
# 9. Reconstruct Original Images
# ============================================================

reconstructed_images = autoencoder.predict(X_test)


# ============================================================
# 10. Visualize Original vs Reconstructed Images
# ============================================================

plt.figure(figsize=(15, 5))

for i in range(10):

    # Original images
    plt.subplot(2, 10, i + 1)

    plt.imshow(
        X_test[i].reshape(28, 28),
        cmap='gray'
    )

    plt.title("Original")
    plt.axis('off')

    # Reconstructed images
    plt.subplot(2, 10, i + 11)

    plt.imshow(
        reconstructed_images[i].reshape(28, 28),
        cmap='gray'
    )

    plt.title("Reconstructed")
    plt.axis('off')

plt.suptitle("Original vs Reconstructed Images")
plt.tight_layout()
plt.show()


# ============================================================
# 11. Plot Training and Validation Loss
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.title("Autoencoder Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# 12. Calculate Reconstruction Error
# ============================================================

reconstruction_error = np.mean(
    np.square(X_test - reconstructed_images)
)

print("\nMean Reconstruction Error:", reconstruction_error)


# ============================================================
# 13. Final Dimensionality Reduction Summary
# ============================================================

print("\n========== FINAL RESULTS ==========")

print("Original Features: 784")
print("Compressed Features: 32")

reduction = ((784 - 32) / 784) * 100

print(f"Dimensionality Reduction: {reduction:.2f}%")

print("Reconstruction Error:", reconstruction_error)

print("\nAutoencoder Implementation Completed Successfully!")
