# 🏦  Credit Scoring Model

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn">
  <img src="https://img.shields.io/badge/Status-Complete-22c55e?style=for-the-badge" alt="Status">
</p>

<p align="center">
  An advanced Machine Learning web application that predicts customer creditworthiness using multiple classification algorithms. Built as part of the <strong>CodeAlpha Machine Learning Internship</strong>.
</p>

---

## 📋 Project Overview

Credit scoring is a critical tool in the financial industry, enabling lenders to assess the risk of extending credit to borrowers. This project implements a **complete ML pipeline** — from data preprocessing to model deployment — featuring:

- **Three ML Models**: Logistic Regression, Decision Tree, Random Forest
- **Full Data Pipeline**: Cleaning, missing value handling, feature engineering, scaling
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1 Score, ROC-AUC
- **Interactive Visualizations**: Confusion matrices, ROC curves, feature importance, distributions
- **Real-time Predictions**: User-friendly interface with confidence scoring
- **Professional UI**: Modern dark-themed design with glassmorphism aesthetics

---

## 🛠️ Technologies Used

| Technology | Purpose |
|-----------|---------|
| **Python 3.9+** | Core programming language |
| **Streamlit** | Interactive web application framework |
| **Scikit-Learn** | Machine learning algorithms & evaluation |
| **Pandas** | Data manipulation & analysis |
| **NumPy** | Numerical computations |
| **Matplotlib** | Data visualization |
| **Seaborn** | Statistical data visualization |
| **Joblib** | Model serialization |

---

## 📊 Dataset Information

The project uses a **synthetic credit scoring dataset** generated with realistic distributions and correlations. This approach ensures:
- ✅ No licensing or download issues
- ✅ Fully self-contained project
- ✅ Reproducible results

### Features (14 attributes)

| Feature | Type | Description |
|---------|------|-------------|
| `age` | Numeric | Customer's age (18-75) |
| `income` | Numeric | Annual income in dollars |
| `debt` | Numeric | Total outstanding debt |
| `loan_amount` | Numeric | Requested loan amount |
| `credit_history_length` | Numeric | Years of credit history |
| `employment_length` | Numeric | Years at current employment |
| `num_credit_lines` | Numeric | Number of open credit lines |
| `num_late_payments` | Numeric | Count of late payments |
| `credit_utilization` | Numeric | Credit utilization rate (%) |
| `debt_to_income_ratio` | Numeric | Debt-to-income percentage |
| `loan_to_income_ratio` | Numeric | Loan-to-income percentage |
| `has_mortgage` | Binary | Mortgage ownership flag |
| `has_default_history` | Binary | Previous default flag |
| `education_level` | Categorical | Highest education attained |

**Target Variable**: `creditworthy` (0 = Not Creditworthy, 1 = Creditworthy)

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/CodeAlpha_CreditScoringModel.git
   cd CodeAlpha_CreditScoringModel
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux/Mac
   venv\Scripts\activate           # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Generate the dataset**
   ```bash
   python dataset/generate_dataset.py
   ```

5. **Train the models** (optional — app can auto-train)
   ```bash
   python models/train_models.py
   ```

6. **Launch the application**
   ```bash
   streamlit run app.py
   ```

7. **Open in browser** at `http://localhost:8501`

---

## 📱 Application Pages

### 🏠 Home
Project overview, description, tech stack, and key capabilities.

### 📊 Data Explorer
Interactive dataset preview, statistical summaries, distribution charts, and correlation heatmaps.

### 🤖 Model Training
One-click model training with comprehensive performance metrics and model comparison charts.

### 📈 Visualizations
Per-model confusion matrices, ROC curves, feature importance plots, and multi-model ROC comparison.

### 🔮 Predict
Enter customer details and receive real-time creditworthiness predictions with confidence percentages across all models.

---

## 📸 Screenshots

> _Add screenshots of each page after running the application._

| Page | Description |
|------|-------------|
| Home | Project overview with glassmorphism cards |
| Data Explorer | Interactive data tables and distribution charts |
| Model Training | Metrics cards and comparison visualizations |
| Visualizations | Confusion matrices, ROC curves, feature importance |
| Predict | Input form with animated prediction results |

---

## 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | ~0.82 | ~0.85 | ~0.88 | ~0.86 | ~0.88 |
| Decision Tree | ~0.79 | ~0.82 | ~0.85 | ~0.83 | ~0.79 |
| Random Forest | ~0.84 | ~0.87 | ~0.89 | ~0.88 | ~0.91 |

> _Actual results may vary slightly due to random seed and data generation._

---

## 📁 Project Structure

```
CodeAlpha_CreditScoringModel/
├── app.py                        # Main Streamlit web application
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── dataset/
│   ├── generate_dataset.py       # Synthetic dataset generator
│   └── credit_scoring.csv        # Generated dataset (1500 records)
├── models/
│   ├── train_models.py           # Model training & evaluation script
│   ├── logistic_regression.joblib # Trained LR model
│   ├── decision_tree.joblib      # Trained DT model
│   ├── random_forest.joblib      # Trained RF model
│   ├── scaler.joblib             # StandardScaler object
│   ├── feature_names.joblib      # Feature name list
│   └── label_encoders.joblib     # Label encoder objects
└── utils/
    ├── __init__.py               # Package initializer
    ├── preprocessing.py          # Data cleaning & feature engineering
    └── visualizations.py         # Chart & plot generation functions
```

---

## 🔮 Future Improvements

- [ ] **Advanced Models**: Add XGBoost, LightGBM, and Neural Network classifiers
- [ ] **Hyperparameter Tuning**: Implement GridSearchCV / RandomizedSearchCV
- [ ] **SHAP Explanations**: Add SHAP values for model interpretability
- [ ] **Real Dataset Integration**: Support uploading custom CSV datasets
- [ ] **API Endpoint**: Add REST API for batch predictions
- [ ] **Docker Support**: Containerize for easy deployment
- [ ] **Cloud Deployment**: Deploy on Streamlit Cloud / AWS / Heroku
- [ ] **Cross-Validation**: Add k-fold cross-validation support
- [ ] **Feature Selection**: Implement automated feature selection algorithms
- [ ] **Report Generation**: Export PDF reports with analysis results

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📄 License

This project is created for educational purposes as part of the **CodeAlpha Machine Learning Internship**.

---

<p align="center">
  Built by <strong>CodeAlpha ML Intern</strong>
</p>

<!-- 3. Run the following commands in the Terminal
Option A: Run directly in your global environment (Fastest)
powershell


pip install -r requirements.txt
streamlit run app.py
Option B: Run in a Virtual Environment (Recommended/Best Practice)
Create the virtual environment:
powershell


python -m venv venv
Activate the virtual environment:
powershell


.\venv\Scripts\Activate.ps1
(If you get a script execution policy error, run Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass first, then run the activate command again).
Install the dependencies:
powershell


pip install -r requirements.txt
Launch the Streamlit app:
powershell


streamlit run app.py
Once the command runs, it will print:

text


  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501 -->