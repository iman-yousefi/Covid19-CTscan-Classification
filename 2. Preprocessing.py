# %% Preprocessing and Normalization
def preprocess_images(images):
    processed = []
    for img in images:

        # Denoise (Gaussian blur)
        img = cv2.GaussianBlur(img, (3, 3), 0)

        # Normalize to [0,1]
        img = img.astype('float32') / 255.0

        # Expand dims for CNN input: (H, W) → (H, W, 1)
        processed.append(np.expand_dims(img, axis=-1))
    return np.array(processed)


# %% Preprocess
X = preprocess_images(X)
y_categorical = tf.keras.utils.to_categorical(y, 2)
print(f"X shape: {X.shape}\ny shape: {y_categorical.shape}\n" + "-"*60)

# %% Train-Validation-Test Split: 64% train, 16% validation, 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y_categorical,
    test_size=0.2,
    random_state=42,
    stratify=y_categorical
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.2,
    random_state=42,
    stratify=y_temp
)
print(
    f"Training set: {X_train.shape[0]} images -> COVID: {np.sum(y_train[:, 1])}, Non-COVID: {np.sum(y_train[:, 0])}")
print(
    f"Validation set: {X_val.shape[0]} images -> COVID: {np.sum(y_val[:, 1])}, Non-COVID: {np.sum(y_val[:, 0])}")
print(
    f"Test set: {X_test.shape[0]} images -> COVID: {np.sum(y_test[:, 1])}, Non-COVID: {np.sum(y_test[:, 0])}")


# %% Data Augmentation
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)
# No augmentation for validation & test
val_datagen = ImageDataGenerator()
test_datagen = ImageDataGenerator()
