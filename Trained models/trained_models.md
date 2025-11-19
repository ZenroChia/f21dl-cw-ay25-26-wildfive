### URL link to all our trained models stored on Google Drive
Because the size of the all the trained models combined are too large for standard git pushes and pulls, we provide a URL link to all our trained models (3 CNN + 3 Baseline models) below:

https://drive.google.com/drive/folders/1RpPJDaLobMRKTntBId-9wsnhaDgGkP6t?usp=sharing

For the Baseline models, you may download them and their scalers, and place them on your machine. Then, update the model and scaler paths in the following scripts to match the locations of the downloaded Baseline model and scaler files to use these prediction scripts on your machines:
1. `scripts/Preprocessing-training-prediction-wildfireDB/KNN-prediction.py`
2. `scripts/Preprocessing-training-prediction-wildfireDB/LR-prediction.py`
3. `scripts/Preprocessing-training-prediction-wildfireDB/RF-prediction.py`

As for the CNN Models, you may link/upload them to your Google drive. Then use Google Colab to update the corresponding model paths in the following notebook file to match the locations of the linked/uploaded CNN model files on your Google Drive to use the prediction scripts of this file on Google Colab:
1. `notebooks/CNN/06_cnn_saved_models_inference.ipynb`

**Note:** It is recommneded to run CNN model predictions on Google Colab due to the fact that the saved CNN models were trained and saved on Google Colab, which uses a TensorFlow version that may not be available on many Windows devices (version 2.19.0). Thus the CNN models should be loaded on the same version, or by using Google Colab to run the notebook.
