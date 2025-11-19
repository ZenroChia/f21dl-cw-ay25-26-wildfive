# Project Timeline & Weekly Updates

## Project Timeline & Milestones

The timeline is divided into five main phases, spanning Week 2 through Week 11.

**Week 2 – 3 (Phase 1):**

- Dataset selection
- Literature review
- Project pitch preparation

**Week 4 – 5 (Phase 2):**

- EDA documentation (Exploratory Data Analysis)
- Data preprocessing
- Feature engineering

**Week 6 – 7 (Phase 3):**

- ML models training
- Neural Network algorithm design

**Week 8 – 9 (Phase 4):**

- Neural Network fine tuning and evaluation
- ML models evaluation

**Week 9 – 11 (Phase 5):**

- Report finalisation
- Presentation preparation

---

## Weekly Progress Updates

### Week 2: Project Initiation & Dataset Discovery

**Ahmed Al-Ansi (H00418777)**

- Discovered and evaluated the Canadian Wildfire Satellite Images Dataset from Kaggle (42,850 labeled RGB images)
- Conducted initial research on wildfire prediction using image data

**Amir Hafiy (H00391253)**

- Researched K-Nearest Neighbors (KNN) algorithm applications in environmental prediction
- Conducted literature review on distance-based classification methods

**Chong Shing Boa (H00456192)**

- Discovered WildfireDB dataset from Zenodo (11.3 million records, 149 features)
- Researched Random Forest applications in large-scale classification problems

**Wee Zhen Hao (H00410783)**

- Investigated deep learning architectures and transfer learning approaches (ResNet, EfficientNet)
- Explored model interpretability techniques (Grad-CAM) for CNN models

**Chia Zheng Rong (H00452635)**

- Conducted literature review on data preprocessing for imbalanced datasets
- Investigated Logistic Regression as baseline model for classification

---

### Week 3: Literature Review & Project Pitch

**Ahmed Al-Ansi (H00418777)**

- Analyzed sample images from Canadian Wildfire Dataset (350x350 pixels, RGB format)
- Contributed to project pitch presentation on CNN methodology

**Amir Hafiy (H00391253)**

- Prepared KNN methodology section for project pitch
- Researched optimal k-values and distance metrics for classification

**Chong Shing Boa (H00456192)**

- Prepared WildfireDB dataset section for project pitch
- Analyzed class distribution (90.57% no spread vs 9.43% spread) and outlined Random Forest strategy

**Wee Zhen Hao (H00410783)**

- Researched pretrained models (VGG16, ResNet-50, EfficientNet-B3) and prepared CNN experimental design
- Created architecture diagrams for presentation

**Chia Zheng Rong (H00452635)**

- Coordinated project pitch presentation structure
- Prepared data preprocessing methodology and Logistic Regression baseline approach

**Team Activity:**

- Collaborative research session and project pitch presentation delivered successfully

---

### Week 4: EDA & Preprocessing (WildfireDB)

**Ahmed Al-Ansi (H00418777)**

- Set up image processing environment (TensorFlow, Keras, Pillow)
- Developed scripts for loading and validating satellite images

**Amir Hafiy (H00391253)**

- Analyzed feature distributions and scaling requirements for KNN implementation
- Prepared feature selection criteria for KNN model

**Chong Shing Boa (H00456192)**

- Analyzed WildfireDB feature completeness and identified high missingness columns (TEMP_ave: 100%)
- Investigated class imbalance issues in target variable

**Wee Zhen Hao (H00410783)**

- Set up deep learning environment with GPU support and tested pretrained model loading
- Created `01_load_and_display_data.ipynb` notebook

**Chia Zheng Rong (H00452635)**

- Developed `preprocess.py` script for tabular data cleaning with median imputation
- Created `EDA_preprocessing_and_logistic_regression.ipynb` notebook

---

### Week 5: Data Preprocessing & Feature Engineering

**Ahmed Al-Ansi (H00418777)**

- Developed image validation scripts (`count_validation.py`, `load_dataset_example.py`)
- Documented preprocessing steps in `satellite images/README.txt`

**Amir Hafiy (H00391253)**

- Implemented feature standardization using StandardScaler

**Chong Shing Boa (H00456192)**

- Implemented strategic sampling to address class imbalance from 11.3M records

**Wee Zhen Hao (H00410783)**

- Designed image resizing pipeline for CNN input (300x300)
- Created train/validation/test split structure (70/15/15)

**Chia Zheng Rong (H00452635)**

- Implemented feature engineering pipeline with StandardScaler normalization
- Discovered issues with EVC vegetation features with the 2012-2015 training/validation set and 2016-2017 test set on Logistic Regression model

---

### Week 6: ML Models Training Initiation

**Ahmed Al-Ansi (H00418777)**

- Implemented VGG16 transfer learning architecture with classification head
- Set up training pipeline with callbacks (EarlyStopping, ModelCheckpoint)

**Amir Hafiy (H00391253)**

- Developed `KNN-training.py` script and `KNN.ipynb` notebook
- Implemented KNN classifier with k-value testing (k=3, 5, 7, 9)

**Chong Shing Boa (H00456192)**

- Developed `RF-training.py` script and `Training RF Model.ipynb` notebook
- Implemented Random Forest classifier with SMOTE on balanced dataset

**Wee Zhen Hao (H00410783)**

- Implemented ResNet-50 transfer learning model in `02_pretrained_models_resnet50_12k.ipynb`
- Set up training infrastructure and initiated training on 12k image subset

**Chia Zheng Rong (H00452635)**

- Solved the temporal distribution mismatch issue of problematic EVC features across training/testing datasets by extracting and using training/validation/testing datsets from the same 2016-2017 dataset
- Developed `LR-training.py` script with regularization parameters
- Integrated Logistic Regression training workflow into EDA notebook

---

### Week 7: Neural Network Algorithm Design & ML Training

**Ahmed Al-Ansi (H00418777)**

- Fine-tuned VGG16 model architecture and developed `05_pretrained_models_vgg16_12k.ipynb`
- Conducted preliminary evaluation on validation set

**Amir Hafiy (H00391253)**

- Completed KNN model training with cross-validation across multiple k-values
- Developed `KNN-prediction.py` for model inference

**Chong Shing Boa (H00456192)**

- Completed Random Forest training with SMOTE and feature importance analysis
- Developed `RF-prediction.py` and created `Random Forest Testing.ipynb`

**Wee Zhen Hao (H00410783)**

- Implemented EfficientNet-B3 transfer learning in `03_pretrained_models_EfficientNetB3_12k.ipynb`
- Completed training runs and compared architectural benefits with ResNet

**Chia Zheng Rong (H00452635)**

- Completed Logistic Regression training and developed `LR-prediction.py`
- Organized repository structure for better code management

---

### Week 8: Model Evaluation & Fine-tuning

**Ahmed Al-Ansi (H00418777)**

- Evaluated VGG16 model performance with accuracy, precision, recall, F1-score metrics
- Generated confusion matrices and ROC curves

**Amir Hafiy (H00391253)**

- Evaluated KNN model across all k-values with ROC-AUC, PR-AUC, precision, recall, F1 metrics
- Selected optimal k-value based on validation performance

**Chong Shing Boa (H00456192)**

- Evaluated Random Forest model achieving ROC-AUC of 0.899 (best baseline performance)
- Analyzed feature importance rankings and SMOTE impact

**Wee Zhen Hao (H00410783)**

- Evaluated ResNet-50 and EfficientNet-B3 models with performance comparisons
- Implemented Grad-CAM visualization in `04_model_with_cam_resnet50_12k.ipynb`

**Chia Zheng Rong (H00452635)**

- Evaluated Logistic Regression baseline and compared with other models
- Set up Google Drive for model sharing

---

### Week 9: Neural Network Fine-tuning & Results Compilation

**Ahmed Al-Ansi (H00418777)**

- Conducted final VGG16 fine-tuning and generated evaluation metrics
- Began writing CNN results and discussion section for report

**Amir Hafiy (H00391253)**

- Performed final KNN hyperparameter optimization and sensitivity analysis
- Began writing KNN experimental plan section for report

**Chong Shing Boa (H00456192)**

- Finalized Random Forest evaluation and comparative analysis
- Began writing Random Forest experimental plan for report

**Wee Zhen Hao (H00410783)**

- Completed Grad-CAM visualization for all CNN models
- Created inference pipeline in `06_cnn_saved_models_inference.ipynb`

**Chia Zheng Rong (H00452635)**

- Created comprehensive README structure and uploaded trained models to Google Drive
- Created `trained_models.md` with download links

---

### Week 10: Report Writing & Documentation

**Ahmed Al-Ansi (H00418777)**

- Wrote Canadian Wildfire Satellite Images Dataset section
- Completed CNN results and discussion with visualizations

**Amir Hafiy (H00391253)**

- Wrote KNN experimental plan and methodology section
- Completed KNN results evaluation with performance comparison tables

**Chong Shing Boa (H00456192)**

- Wrote WildfireDB Dataset section and Random Forest experimental plan
- Conducted overall report trimming and formatting

**Wee Zhen Hao (H00410783)**

- Wrote CNN experimental plan section with transfer learning methodology
- Updated README documentation with final structure

**Chia Zheng Rong (H00452635)**

- Wrote Logistic Regression experimental plan and results
- Finalized GitHub repository documentation

**Team Activity:**

- Collaborative report review and ensured consistency across all sections

---

### Week 11: Report Finalization & Presentation Preparation

**Ahmed Al-Ansi (H00418777)**

- Finalized CNN results section and created presentation slides for VGG16 methodology
- Conducted rehearsal for CNN section presentation

**Amir Hafiy (H00391253)**

- Finalized KNN results and created presentation slides for KNN methodology
- Conducted rehearsal for KNN section presentation

**Chong Shing Boa (H00456192)**

- Finalized Random Forest section and created presentation slides
- Performed final report trimming to meet page limits

**Wee Zhen Hao (H00410783)**

- Created presentation slides for ResNet-50 and EfficientNet-B3 with Grad-CAM visualization
- Updated final README documentation

**Chia Zheng Rong (H00452635)**

- Created presentation slides for data pipeline and methodology overview
- Finalized GitHub repository with all documentation

**Team Activity:**

- Full presentation rehearsal and final report submission
- Peer assessment form completion

---

## Individual Contributions Summary

### Ahmed Al-Ansi (H00418777)

- Data analysis and preprocessing for CNN satellite images
- VGG16 model training and evaluation
- CNN results and discussions in report
- Discovered and validated Canadian Wildfire Satellite Images Dataset

### Amir Hafiy (H00391253)

- KNN model training and evaluation
- Canadian Wildfire Satellite Images Dataset section in report
- KNN experimental plan and results documentation
- KNN hyperparameter fine-tuning and optimization

### Chong Shing Boa (H00456192)

- Random Forest training and testing
- WildfireDB Dataset section in report
- Random Forest experimental plan and results documentation
- Report trimming and formatting
- Discovered and validated WildfireDB dataset

### Wee Zhen Hao (H00410783)

- CNN implementation (ResNet-50 and EfficientNet-B3)
- Grad-CAM visualization and model interpretability
- CNN experimental plan in report
- README documentation and repository structure

### Chia Zheng Rong (H00452635)

- Data analysis and preprocessing for WildfireDB
- Feature engineering for tabular data
- Logistic Regression training and evaluation
- Polished organization of GitHub repository
- Model storage and documentation coordination

---

## Collaborative Efforts

Throughout the project, all team members:

- Wrote individual sections of the report for their respective contributions
- Created presentation slides for their specific areas of work
- Participated in collaborative research sessions before presentations
- Conducted peer reviews of code and documentation
- Maintained consistent communication for project coordination
- Contributed equally to the project's success

The team successfully split work according to individual strengths while maintaining regular communication and collaboration to ensure project cohesion and timely delivery of all milestones.
