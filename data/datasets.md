### URL links to the original and processed datasets

**Note:** that there are two sets of processed datasets for WildfireDB, while one of them (within "Random Forest + Logistic Regression" sub-directory) is for the use of our trained Random Forest and Logistic Regression models, the other one (within "K-NN" sub-directory) is only for the use of our trained KNN model.

WildfireDB:
- Original: https://zenodo.org/records/5636429
- Preprocessed: https://drive.google.com/drive/folders/1wy6I4qloUrqopCg0VH32wN4mHT4YcbmG?usp=sharing

Satellite Image dataset:
- Original: https://www.kaggle.com/datasets/abdelghaniaaba/wildfire-prediction-dataset
- Preprocessed: https://drive.google.com/drive/folders/1dsZxYmbPmw_JADopyeBrkwBhN1gJPkIU?usp=sharing

You may download the WildfireDB datasets and place them on your machine. Then, update the corresponding paths in the following scripts to match the locations of the downloaded WildfireDB dataset files:
1. `scripts/Preprocessing-training-prediction-wildfireDB/KNN-prediction.py`
2. `scripts/Preprocessing-training-prediction-wildfireDB/LR-prediction.py`
3. `scripts/Preprocessing-training-prediction-wildfireDB/RF-prediction.py`

For CNN model predictions, you may link/upload the Satellite Image datasets to your Google drive. Then use Google Colab to update the corresponding dataset paths in the following notebook file to match the locations of the linked/uploaded Satellite Image dataset files on your Google Drive to use the prediction scripts of this file on Google Colab:
1. `notebooks/CNN/06_cnn_saved_models_inference.ipynb`

**Note:** It is recommneded to run CNN model predictions on Google Colab due to the fact that the saved CNN models were trained and saved on Google Colab, which uses a TensorFlow version that may not be available on many Windows devices (version 2.19.0). Thus the CNN models should be loaded on the same version, or by using Google Colab to run the notebook.
