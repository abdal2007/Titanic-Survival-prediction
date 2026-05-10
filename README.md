#  Titanic Survival Prediction

A complete end-to-end Machine Learning project predicting survival on the Titanic using Python, Pandas, and Scikit-Learn.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3-orange?style=flat-square&logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-green?style=flat-square)

---

##  Project Overview

This project applies supervised machine learning to predict whether a passenger survived the Titanic disaster based on features like age, gender, passenger class, and more.

**Key Results:**
-  Achieved **~82% accuracy** on test data
-  Used **Random Forest Classifier** as final model
-  Performed full EDA, feature engineering, and model evaluation

---

##  Project Structure

```
titanic-survival-prediction/
│
├── data/
│   └── titanic.csv              # Dataset
│
├── notebooks/
│   └── titanic_analysis.ipynb   # Full Jupyter Notebook (EDA + Modeling)
│
├── src/
│   ├── preprocess.py            # Data cleaning & feature engineering
│   ├── train.py                 # Model training script
│   └── evaluate.py              # Model evaluation script
│
├── outputs/
│   └── model_report.txt         # Final accuracy & classification report
│
├── requirements.txt             # Dependencies
└── README.md                    # Project documentation
```

---

##  Dataset

- **Source:** [Kaggle - Titanic Dataset](https://www.kaggle.com/c/titanic/data)
- **Size:** 891 passengers, 12 features
- **Target:** `Survived` (0 = No, 1 = Yes)

**Features Used:**
| Feature | Description |
|---------|-------------|
| Pclass | Ticket class (1st, 2nd, 3rd) |
| Sex | Gender |
| Age | Age in years |
| SibSp | # of siblings/spouses aboard |
| Parch | # of parents/children aboard |
| Fare | Passenger fare |
| Embarked | Port of embarkation |

---

##  How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/titanic-survival-prediction.git
cd titanic-survival-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the training script
```bash
python src/train.py
```

### 4. Or open the Jupyter Notebook
```bash
jupyter notebook notebooks/titanic_analysis.ipynb
```

---

##  Results

| Model | Accuracy |
|-------|----------|
| Logistic Regression | 79.8% |
| Decision Tree | 78.2% |
| **Random Forest** | **82.1%** |

---

##  Tech Stack

- **Python 3.9+**
- **Pandas** - Data manipulation
- **NumPy** - Numerical operations
- **Matplotlib & Seaborn** - Data visualization
- **Scikit-Learn** - Machine learning models

---

##  Author

**Ahmad Abdal**
-  [LinkedIn]([https://linkedin.com/in/yourprofile](https://www.linkedin.com/in/ahmad-abdal-a85647375/))
-  [GitHub]([https://github.com/yourusername](https://github.com/abdal2007))

---

##  License

This project is open source and available under the [MIT License](LICENSE).
