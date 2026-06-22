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







