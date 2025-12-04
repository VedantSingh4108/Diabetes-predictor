# 🏥 Diabetes Prediction & Model Explainability Analysis

## 📌 Project Overview
This project builds a machine learning solution to predict whether a patient has diabetes based on diagnostic measures. Beyond achieving high predictive accuracy, the core focus of this project is **Explainable AI (XAI)**—specifically, a critical comparison between **LIME** and **SHAP** to understand *why* the models make their decisions.

## 📊 The Dataset
**Source:** PIMA Indians Diabetes Dataset
**Features:** 8 diagnostic predictors including Glucose, BMI, Insulin, Age, Blood Pressure, etc.
**Target:** Binary Outcome (0 = Non-Diabetic, 1 = Diabetic)

## 🛠️ Methodology & Workflow

### 1. Exploratory Data Analysis (EDA) & Cleaning
- **Handling Missing Values:** Identified hidden missing values (encoded as `0` in columns like `Insulin` and `SkinThickness`) and imputed them using the **median** to avoid skewing the data.
- **Outlier Detection:** Visualized outliers using boxplots and managed them using the **Interquartile Range (IQR)** method to prevent model distortion.
- **Feature Scaling:** Applied `StandardScaler` to normalize features (e.g., Glucose vs. DiabetesPedigreeFunction) for linear model stability.

### 2. Handling Imbalance
- **Problem:** The dataset was heavily biased towards non-diabetic cases (500 vs 268).
- **Solution:** Implemented **SMOTE (Synthetic Minority Over-sampling Technique)** on the training data only. This prevented the model from becoming biased towards the majority class while avoiding data leakage.

### 3. Model Training & Comparison
We trained and compared two distinct types of models to understand the nature of the data:
- **Logistic Regression (Baseline):** A linear model used to establish a baseline.
    - *Accuracy:* **71%**
- **Random Forest Classifier (Champion):** An ensemble of decision trees to capture complex, non-linear relationships between health markers.
    - *Accuracy:* **77%**
    - *Conclusion:* The performance gap proves that diabetes risk factors interact in complex, non-linear ways that simple linear models miss.

## 🔍 Model Explainability (The "Why")
This project performs a critical analysis of two popular XAI frameworks:

### ❌ LIME (Local Interpretable Model-agnostic Explanations)
- **Findings:** We discovered that LIME was unreliable for this dataset.
- **Evidence:** The **Fidelity Score** (which measures how well LIME mimics the actual model) was consistently low (< 0.60), regardless of parameter tuning. This means LIME's explanations could not be mathematically trusted.

### ✅ SHAP (SHapley Additive exPlanations)
- **Findings:** SHAP provided a robust, mathematically grounded explanation based on Game Theory.
- **Key Insights:**
    - **Global Importance:** `Glucose`, `BMI`, and `Age` were identified as the top 3 most critical risk factors.
    - **Local Explanation:** We successfully visualized individual patient predictions, showing exactly how high glucose "pushed" specific patients toward a positive diagnosis.

## 💻 Tech Stack
- **Language:** Python
- **Libraries:** Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn
- **Advanced Tech:** SMOTE (Imbalanced-learn), SHAP, LIME

## 🚀 How to Run
1. Clone the repository.
2. Install dependencies: `pip install pandas numpy scikit-learn shap lime imbalanced-learn matplotlib seaborn`
3. Run the Jupyter Notebook: `jupyter notebook diabetes_predictor.ipynb`
