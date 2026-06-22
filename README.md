"# PridictionModelDhairya" 
# Diabetes Prediction using Support Vector Machine (SVM)

## 📌 Project Overview

This project uses Machine Learning to predict whether a patient is diabetic or not based on various medical attributes. The model is built using the Support Vector Machine (SVM) algorithm and trained on the Diabetes dataset.

The workflow includes data loading, preprocessing, feature scaling, train-test splitting, model training, and performance evaluation.

---

## 🎯 Objective

To develop a machine learning model that can accurately predict diabetes using patient health data.

---

## 📂 Dataset

The dataset contains medical information of patients such as:

* Pregnancies
* Glucose Level
* Blood Pressure
* Skin Thickness
* Insulin
* BMI (Body Mass Index)
* Diabetes Pedigree Function
* Age
* Outcome (Target Variable)

### Target Variable

| Value | Meaning      |
| ----- | ------------ |
| 0     | Non-Diabetic |
| 1     | Diabetic     |

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn

### Libraries

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
```

---

## 🚀 Project Workflow

### Step 1: Import Required Libraries

Import all necessary Python libraries for data manipulation, preprocessing, model building, and evaluation.

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
```

---

### Step 2: Load Dataset

Load the diabetes dataset into a Pandas DataFrame.

```python
df = pd.read_csv('diabetes.csv')
```

---

### Step 3: Explore the Dataset

Analyze the dataset structure and statistical information.

```python
df.head()
df.shape
df.describe()
```

This helps understand:

* Number of rows and columns
* Data distribution
* Mean, Standard Deviation, Minimum and Maximum values

---

### Step 4: Analyze Target Variable

Check the distribution of diabetic and non-diabetic patients.

```python
df['Outcome'].value_counts()
```

Calculate average values grouped by outcome.

```python
df.groupby('Outcome').mean()
```

---

### Step 5: Separate Features and Target

Create feature matrix (X) and target vector (Y).

```python
x = df.drop(columns='Outcome', axis=1)
y = df['Outcome']
```

---

### Step 6: Feature Scaling

Standardize all feature values using StandardScaler.

```python
scaler = StandardScaler()
scaler.fit(x)
x_std = scaler.transform(x)
```

Feature scaling improves model performance and training efficiency.

---

### Step 7: Split Dataset

Divide the dataset into training and testing sets.

```python
x_train, x_test, y_train, y_test = train_test_split(
    x_std,
    y,
    test_size=0.2,
    stratify=y,
    random_state=2
)
```

* Training Data: 80%
* Testing Data: 20%

---

### Step 8: Train SVM Model

Create and train the Support Vector Machine classifier.

```python
model = svm.SVC(kernel='linear')
model.fit(x_train, y_train)
```

---

### Step 9: Make Predictions

Generate predictions on training data.

```python
x_train_pred = model.predict(x_train)
```

---

### Step 10: Evaluate Model

Calculate training accuracy.

```python
accuracy = accuracy_score(y_train, x_train_pred)
print(accuracy)
```

Additional evaluation metrics can also be used:

```python
classification_report()
confusion_matrix()
```

---

## 📊 Machine Learning Model

### Algorithm Used

**Support Vector Machine (SVM)**

Kernel Used:

```python
kernel='linear'
```

Why SVM?

* Effective for classification problems
* Works well on structured datasets
* Handles high-dimensional data efficiently

---

## 📁 Project Structure

```text
Diabetes-Prediction/
│
├── diabetes.csv
├── diabetes_prediction.ipynb
├── README.md
│
└── requirements.txt
```

---

## ▶️ How to Run

### Clone Repository

```bash
git clone https://github.com/your-username/Diabetes-Prediction.git
```

### Navigate to Project Folder

```bash
cd Diabetes-Prediction
```

### Install Dependencies

```bash
pip install pandas numpy scikit-learn
```

### Run Notebook

Open Jupyter Notebook and execute all cells sequentially.

```bash
jupyter notebook
```

---

## 📈 Expected Output

The model predicts whether a patient is:

* Diabetic (1)
* Non-Diabetic (0)

and displays the model accuracy score.

---

## 🔮 Future Improvements

* Hyperparameter Tuning
* Cross Validation
* Feature Selection
* Deployment using Flask or Streamlit
* Model Comparison with Random Forest and XGBoost

---

## 👨‍💻 Author

Machine Learning Project for Diabetes Prediction using Support Vector Machine (SVM) in Python.





# 🏠 House Price Prediction Using Random Forest Regression

## 📌 Project Overview

This project aims to predict house prices using Machine Learning. A Random Forest Regression model is trained on housing data to learn the relationship between property features and their market prices.

The project demonstrates a complete machine learning workflow, including data loading, preprocessing, train-test splitting, model training, prediction, and performance evaluation.

---

# 🎯 Objective

To build a machine learning model that accurately predicts house prices based on various housing features using the Random Forest Regression algorithm.

---

# 📂 Dataset

The dataset contains multiple house-related features and a target variable:

### Features

Examples may include:

* Number of Bedrooms
* Number of Bathrooms
* Square Footage
* Location Information
* Age of Property
* Other Housing Attributes

### Target Variable

| Column | Description         |
| ------ | ------------------- |
| price  | House Selling Price |

---

# 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn

---

# 📚 Required Libraries

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
```

---

# 🚀 Project Workflow

## Step 1: Import Required Libraries

Import all necessary libraries for data manipulation, model training, and evaluation.

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
```

---

## Step 2: Load Dataset

Load the housing dataset into a Pandas DataFrame.

```python
df = pd.read_csv('house_prices.csv')
```

Preview the dataset:

```python
df.head()
```

---

## Step 3: Separate Features and Target Variable

Create input features (X) and target variable (y).

```python
X = df.drop(columns=['price'], axis=1)
y = df['price']
```

Where:

* **X** contains all house features.
* **y** contains house prices.

---

## Step 4: Split Dataset

Divide the dataset into training and testing sets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### Data Distribution

* Training Data → 80%
* Testing Data → 20%

---

## Step 5: Train Random Forest Regression Model

Initialize and train the Random Forest Regressor.

```python
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=2
)

model.fit(X_train, y_train)
```

### Parameters Used

| Parameter    | Value |
| ------------ | ----- |
| n_estimators | 200   |
| max_depth    | 10    |
| random_state | 2     |

---

## Step 6: Generate Predictions

Predict house prices using the trained model.

```python
train_predictions = model.predict(X_train)
```

---

## Step 7: Evaluate Model Performance

Calculate the R² Score to measure model performance.

```python
r2 = r2_score(y_train, train_predictions)
print(r2)
```

### Evaluation Metrics

* **R² Score**

  * Measures how well the model explains the variance in house prices.
  * Value closer to **1** indicates better performance.

* **Mean Squared Error (MSE)**

  * Can also be used to evaluate prediction errors.

```python
mean_squared_error(y_train, train_predictions)
```

---

# 🤖 Machine Learning Model

## Random Forest Regression

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction accuracy and reduce overfitting.

### Advantages

* Handles non-linear relationships effectively
* Reduces overfitting compared to single decision trees
* Works well with large datasets
* Provides robust predictions

---

# 📁 Project Structure

```text
House-Price-Prediction/
│
├── house_prices.csv
├── house_price_prediction.ipynb
├── README.md
└── requirements.txt
```

---

# ▶️ Installation

## Clone Repository

```bash
git clone https://github.com/your-username/House-Price-Prediction.git
```

## Navigate to Project Directory

```bash
cd House-Price-Prediction
```

## Install Dependencies

```bash
pip install pandas numpy scikit-learn
```

---

# ▶️ Run the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and execute all cells in sequence.

---

# 📊 Expected Output

The model will:

* Learn patterns from housing data
* Predict house prices
* Display R² Score indicating model performance

Example Output:

```text
R² Score: 0.92
```

*(Actual score may vary depending on the dataset.)*

---

# 🔮 Future Improvements

* Hyperparameter Tuning
* Feature Engineering
* Cross Validation
* Model Comparison (XGBoost, Gradient Boosting, Linear Regression)
* Deployment using Flask or Streamlit
* Interactive Web Dashboard

---

# 👨‍💻 Author

House Price Prediction Machine Learning Project using Random Forest Regression and Python.


