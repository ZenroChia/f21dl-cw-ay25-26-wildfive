Wildfire Prediction Dataset (Preprocessed)
------------------------------------------
- All images resized to 300x300 RGB
- Balanced classes: wildfire / nowildfire
- Removed corrupt images
- Dataset split:
    Train: 30249 images (15750 wildfire, 14499 nowildfire)
    Validation: 6300 images (3480 wildfire, 2820 nowildfire)
    Test: 6299 images (3479 wildfire, 2820 nowildfire)
- Structure is compatible with TensorFlow and PyTorch dataset loaders.
- Normalization (dividing by 255.0) should be done during model training (refer to load_dataset_example.py)
