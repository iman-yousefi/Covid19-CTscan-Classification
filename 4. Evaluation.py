# %% Model Evaluation on Test Set

# Predictions on test set
test_predictions = model.predict(X_test)
test_pred_classes = np.argmax(test_predictions, axis=1)
test_true_classes = np.argmax(y_test, axis=1)

# Calculate accuracy
test_accuracy = accuracy_score(test_true_classes, test_pred_classses)
print(f"Test Accuracy: {test_accuracy:.4f}")

# Classification report
print("\nClassification Report:")
print(classification_report(test_true_classes, test_pred_classes,
                            target_names=['Non-COVID', 'COVID']))


# %% Training History Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Plot training & validation accuracy
ax1.plot(history.history['accuracy'], label='Training Accuracy')
ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
ax1.set_title('Model Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True)

# Plot training & validation loss
ax2.plot(history.history['loss'], label='Training Loss')
ax2.plot(history.history['val_loss'], label='Validation Loss')
ax2.set_title('Model Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

# %% Confusion Matrix
cm = confusion_matrix(test_true_classes, test_pred_classes)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-COVID', 'COVID'],
            yticklabels=['Non-COVID', 'COVID'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn)  # Recall for COVID class
specificity = tn / (tn + fp)  # Recall for Non-COVID class
precision_covid = tp / (tp + fp)  # Precision for COVID class

print(f"Sensitivity (COVID Recall): {sensitivity:.4f}")
print(f"Specificity (Non-COVID Recall): {specificity:.4f}")
print(f"COVID Precision: {precision_covid:.4f}")


# %% Model Performance Summary
print("="*50 + "\nCOVID CLASSIFICATION MODEL SUMMARY\n" + "="*50)
print(f"Total Images Processed: {len(X):,}")
print(f"Training Images: {len(X_train):,}")
print(f"Validation Images: {len(X_val):,}")
print(f"Test Images: {len(X_test):,}")
print(f"\nFinal Test Accuracy: {test_accuracy:.4f}")
print(f"Sensitivity (COVID Detection): {sensitivity:.4f}")
print(f"Specificity (Non-COVID Detection): {specificity:.4f}\n" + "="*50)
