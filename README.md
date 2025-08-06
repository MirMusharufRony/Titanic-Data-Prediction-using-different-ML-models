# Titanic Survival Prediction -- Multi-Model Approach

This project predicts passenger survival on the **Titanic** dataset
using various **machine learning** and **deep learning** models. It
covers a complete **data preprocessing pipeline**, **exploratory data
analysis (EDA)**, **feature engineering**, and **model comparison** to
select the best-performing approach.

------------------------------------------------------------------------

## **1. Project Workflow**

### **Step 1: Data Loading & Exploration**

-   Loaded training and test datasets (`titanic_train.csv`,
    `titanic_test.csv`).
-   Performed **EDA**:
    -   Visualized missing values using heatmaps.
    -   Plotted survival rates by **Sex**, **Pclass**, **SibSp**, and
        **Fare**.
    -   Visualized **Age** and **Fare** distributions.
    -   Explored relationships between **Age** and **Pclass** using
        boxplots.

### **Step 2: Handling Missing Data**

-   **Age**: Imputed missing values using a **RandomForestRegressor**
    based on `Pclass, Sex, SibSp, Parch, Fare, Embarked`.
-   **Fare**: Filled missing values with the median.
-   **Embarked**: Filled missing values with the mode.
-   **Cabin**: Dropped due to high missingness (\>75%).

### **Step 3: Feature Engineering**

-   **Sex** & **Embarked**: Converted to dummy variables (one-hot
    encoding).
-   **Ticket**: Extracted a **Ticket Prefix** (categorical feature).
-   **Dropped**: `PassengerId`, `Name`, and the raw `Ticket` column.
-   **Scaling**: Applied **MinMaxScaler** to normalize numerical
    features.

### **Step 4: Splitting & Scaling**

-   Split the data into **training** (80%) and **testing** (20%).
-   Scaled features for all models.

------------------------------------------------------------------------

## **2. Models Used**

We trained and evaluated multiple models: 1. **Logistic Regression** (L1
& L2 regularization) 2. **K-Nearest Neighbors (KNN)** (optimized K) 3.
**Random Forest Classifier** 4. **Support Vector Machine (SVM)** with
**GridSearchCV** 5. **Logistic Regression with Lasso & Ridge** 6.
**Artificial Neural Network (ANN)** with dropout regularization

------------------------------------------------------------------------

## **3. Model Results**

Below are the **accuracy scores** and performance metrics for each model
on the validation set:

### **Logistic Regression**

-   **Accuracy**: 0.8101

### **KNN**

-   **Accuracy**: 0.7933

### **Random Forest**

-   **Accuracy**: 0.8212

### **SVM**

-   **Accuracy**: 0.7933

### **Grid Search CV (SVM)**

-   **Accuracy**: 0.8101

### **Logistic Regression (L1 -- Lasso)**

-   **Accuracy**: 0.8156

### **Logistic Regression (L2 -- Ridge)**

-   **Accuracy**: 0.8045

### **Artificial Neural Network (ANN)**

-   **Accuracy**: **0.8324**

------------------------------------------------------------------------

## **4. Best Performing Model**

-   **Artificial Neural Network (ANN)** achieved the **highest accuracy
    (83.24%)**, along with a balanced precision-recall performance.\
-   Therefore, **ANN** was selected as the final model for predictions
    on the test dataset.

------------------------------------------------------------------------

## **5. Final Prediction**

-   Used the **ANN model** to predict survival on the **Titanic test
    dataset**.
-   Saved the predictions in **`titanic_submission.csv`**.

------------------------------------------------------------------------

## **6. Key Learnings**

-   **Feature engineering** (Ticket Prefix, one-hot encoding)
    significantly improved model performance.
-   **Random forest imputation** for Age outperformed mean/median
    filling.
-   **ANN with dropout** and **threshold tuning (0.35)** gave the best
    balance between bias & variance.
-   **Traditional models** like Logistic Regression and Random Forest
    performed well but did not surpass ANN.

------------------------------------------------------------------------

## **7. Next Steps**

-   Try **ensemble models** (ANN + Random Forest) for possible
    performance gain.
-   Experiment with **Title extraction** from `Name` (e.g., Mr, Mrs,
    Miss, Master).
-   Tune **ANN hyperparameters** (layers, neurons, learning rate) for
    further improvement.

------------------------------------------------------------------------

### **Author**

**Md Mir Musharuf Hussain Rony**\
📧 *mdmirmusharuf@gmail.com*
