# 🌳 Customer Churn Prediction Using Decision Tree

## 📌 Project Overview

This project uses a **Decision Tree Classifier** to predict customer churn.

Customer churn refers to whether a customer leaves or stops using a company's service. The goal of this project is to analyze customer information and build a machine learning model that predicts whether a customer is likely to churn.

The project includes:

* Data loading
* Data exploration
* Data cleaning
* Handling missing values
* Converting categorical data into numerical values
* Exploratory Data Analysis
* Correlation analysis
* Splitting the dataset into training and testing data
* Training a Decision Tree Classifier
* Evaluating training and testing accuracy

---

## 📊 Dataset

The dataset used in this project is:

```text
customer_churn (3).csv
```

The dataset contains customer-related information such as:

* Gender
* Senior Citizen
* Partner
* Dependents
* Tenure
* Phone Service
* Multiple Lines
* Internet Service
* Online Security
* Online Backup
* Device Protection
* Tech Support
* Streaming TV
* Streaming Movies
* Contract
* Paperless Billing
* Payment Method
* Monthly Charges
* Total Charges
* Churn

The target variable is:

```text
Churn
```

The model predicts whether a customer will churn based on the available customer information.

---

## 🛠️ Technologies and Libraries Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

### Libraries Used

```python
import pandas as pd
import numpy as np

from sklearn import tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

import matplotlib.pyplot as plt
import seaborn as sns
```

---

# 📥 Loading the Dataset

The customer churn dataset is loaded using Pandas.

```python
churn_data = pd.read_csv('customer_churn (3).csv')
```

The dataset was then explored using:

```python
churn_data.head()
churn_data.columns
churn_data.shape
churn_data.dtypes
churn_data.info()
```

---

# 🔍 Exploratory Data Analysis

Basic analysis was performed to understand the dataset.

The following operations were used:

* Checking the number of columns
* Checking the dataset shape
* Checking data types
* Viewing dataset information
* Generating statistical summaries

```python
churn_data.describe()
```

For categorical columns:

```python
churn_data.describe(include='object')
```

---

# 🧹 Data Cleaning

## Converting TotalCharges to Numeric

The `TotalCharges` column was converted into numeric format.

```python
churn_data['TotalCharges'] = pd.to_numeric(
    churn_data['TotalCharges'],
    errors='coerce'
)
```

Invalid values were converted to missing values.

---

## Handling Missing Values

Missing values were checked using:

```python
churn_data.isnull().sum()
```

Rows containing missing values were removed.

```python
churn_data.dropna(inplace=True)
```

---

## Removing Customer ID

The `customerID` column was removed because it is only a unique identifier and is not used as a feature for model training.

```python
churn_data.drop(
    columns=['customerID'],
    inplace=True
)
```

---

# 🔄 Data Preprocessing

The categorical columns were converted into numerical values.

For example:

```python
churn_data['gender'] = churn_data['gender'].str.strip().map({
    'Female': 0,
    'Male': 1
})
```

Binary columns such as `Partner`, `Dependents`, and `PhoneService` were also converted into numerical values.

Example:

```python
churn_data['Partner'] = churn_data['Partner'].str.strip().map({
    'No': 0,
    'Yes': 1
})
```

Some columns contain three categories.

For example:

```python
churn_data['InternetService'] = churn_data[
    'InternetService'
].str.strip().map({
    'DSL': 0,
    'Fiber optic': 1,
    'No': 2
})
```

Similarly, other service-related features were converted into numerical values for machine learning.

---

# 📊 Churn Distribution

The percentage distribution of customer churn was analyzed.

```python
churn_data['Churn'].value_counts(
    normalize=True
) * 100
```

A bar chart was created to visualize the churn distribution.

```python
churn_data['Churn'].value_counts(
    normalize=True
).plot(
    kind='bar',
    figsize=(6,8),
    color='green'
)
```

This helps understand the distribution of customers who churned and those who did not.

---

# 🔥 Correlation Analysis

A correlation heatmap was created to analyze the relationship between different features.

```python
plt.figure(figsize=(10,8))

sns.heatmap(
    churn_data.corr(),
    cmap='Blues',
    annot=True,
    fmt='.1f'
)

plt.show()
```

The heatmap helps visualize correlations between the numerical features in the dataset.

---

# 🎯 Feature and Target Selection

The dataset was divided into:

* **Features (X)** — Input variables used for prediction
* **Target (y)** — Customer churn

```python
x = churn_data.iloc[:, :-1]
y = churn_data.iloc[:, -1]
```

---

# ✂️ Train-Test Split

The dataset was divided into training and testing data.

```python
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=0
)
```

* **80%** of the data is used for training.
* **20%** of the data is used for testing.

The `random_state=0` ensures reproducible results.

---

# 🌳 Decision Tree Model

A Decision Tree Classifier was created and trained using the training data.

```python
clf = tree.DecisionTreeClassifier()

clf.fit(
    x_train,
    y_train
)
```

---

# 🔮 Making Predictions

Predictions were generated for both the training and testing datasets.

```python
y_train_pred = clf.predict(x_train)

y_test_pred = clf.predict(x_test)
```

---

# 📈 Model Evaluation

The model performance was evaluated using accuracy.

```python
print(
    f'Train Accuracy: '
    f'{accuracy_score(y_train, y_train_pred) * 100}'
)

print(
    f'Test Accuracy: '
    f'{accuracy_score(y_test, y_test_pred) * 100}'
)
```

The project compares:

* Training Accuracy
* Testing Accuracy

This helps evaluate how well the Decision Tree model performs on both known and unseen data.

---

# 📁 Project Structure

```text
Customer-Churn-Prediction/
│
├── Decision__Tree.ipynb
├── customer_churn (3).csv
└── README.md
```

---

# ▶️ How to Run the Project

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the Project Folder

```bash
cd Customer-Churn-Prediction
```

### 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 4. Open Jupyter Notebook

```bash
jupyter notebook
```

### 5. Run the Notebook

Open:

```text
Decision__Tree.ipynb
```

Make sure the dataset file:

```text
customer_churn (3).csv
```

is available in the project directory.

---

# 🧠 Key Learnings

Through this project, I learned:

* How to load a dataset using Pandas
* How to perform Exploratory Data Analysis
* How to inspect dataset structure and data types
* How to convert data into appropriate formats
* How to handle missing values
* How to remove unnecessary columns
* How to convert categorical data into numerical values
* How to analyze class distribution
* How to create a correlation heatmap
* How to select features and target variables
* How to split data into training and testing sets
* How to train a Decision Tree Classifier
* How to make predictions
* How to evaluate a machine learning model using accuracy

---

# 🚀 Future Improvements

Possible improvements for this project include:

* Hyperparameter tuning for the Decision Tree
* Visualizing the Decision Tree
* Using a Random Forest Classifier
* Comparing multiple machine learning models
* Using Precision, Recall, and F1-score for evaluation
* Adding a Confusion Matrix
* Handling class imbalance
* Deploying the model using Streamlit

---

# 👨‍💻 Author

**Tata Lakshman Kumar**

Aspiring AI/ML Engineer
