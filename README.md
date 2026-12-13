# ❤️ CardioCare – Cardiovascular Risk Assessment System

### AI-Based Heart Disease Risk Assessment Using Bayesian Networks

\<p align="center">   \<a href="[https://cardiocare-bayesian-risk-assessment-cprewtdbvz2pfqwuwouqpd.streamlit.app/](https://cardiocare-bayesian-risk-assessment-cprewtdbvz2pfqwuwouqpd.streamlit.app/)">     \<strong>🚀 Live Demo – Try CardioCare\</strong>   \</a> \</p>

## 📌 Project Overview

CardioCare is an interactive cardiovascular disease risk assessment system developed using Python, Streamlit, and Bayesian Networks.

The application uses a trained Discrete Bayesian Network to estimate the probability of heart disease based on selected health-related attributes. It also provides interactive data visualizations and insights into the heart disease dataset.

The project demonstrates how probabilistic machine learning can be integrated into a user-friendly web application.

## 🎯 Objectives

- Develop a cardiovascular disease risk assessment application.
- Implement a Discrete Bayesian Network for probabilistic inference.
- Estimate heart disease probabilities using input attributes.
- Explore dataset patterns through interactive visualizations.
- Build an interactive web application using Streamlit.

## ✨ Key Features

- **Home Page:** Introduction and overview of CardioCare.
- **Risk Assessment:** Enter health-related attributes and obtain model-estimated probabilities.
- **Bayesian Network:** Visualize the network structure and relationships.
- **Analytics Dashboard:** Explore dataset distributions and visual summaries.
- **About Page:** Project objectives, technologies, and model information.

## 🧠 Machine Learning Model

CardioCare uses a Discrete Bayesian Network with:

- 14 nodes
- 13 directed edges
- 1 target variable: `heart_disease`
- 13 input features

The model uses Bayesian parameter estimation and Variable Elimination for probabilistic inference.

### Input Features

- Age
- Sex
- Chest Pain Type (cp)
- Resting Blood Pressure (trestbps)
- Cholesterol (chol)
- Fasting Blood Sugar (fbs)
- Resting ECG (restecg)
- Maximum Heart Rate (thalach)
- Exercise-Induced Angina (exang)
- ST Depression (oldpeak)
- Slope
- Number of Major Vessels (ca)
- Thalassemia (thal)

## 🛠️ Technologies Used

| Technology   | Purpose                                         |
| ------------ | ----------------------------------------------- |
| Python       | Programming language                            |
| Streamlit    | Web application                                 |
| Pandas       | Data manipulation                               |
| NumPy        | Numerical operations                            |
| Scikit-learn | Data preparation and machine learning utilities |
| pgmpy        | Bayesian Network implementation                 |
| Joblib       | Model serialization                             |
| Matplotlib   | Data visualization                              |
| NetworkX     | Network visualization                           |

## 📂 Project Structure

```text
Cardiovascular_Risk_System/
│
├── app.py
├── bayesian_model.py
├── bayesian_model.pkl
├── data_cleaning.py
├── data_preparation.py
├── save_model.py
├── requirements.txt
│
└── dataset/
    ├── heart_disease.csv
    └── cleaned_heart_disease.csv
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Cardiovascular_Risk_System
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🌐 Live Application

**Try CardioCare here:**

[https://cardiocare-bayesian-risk-assessment-cprewtdbvz2pfqwuwouqpd.streamlit.app/](https://cardiocare-bayesian-risk-assessment-cprewtdbvz2pfqwuwouqpd.streamlit.app/)

## 📊 Model Validation

The trained Bayesian Network was tested for:

- Successful model loading using Joblib.
- Network structure verification.
- Model consistency using `check_model()`.
- Probability inference using Variable Elimination.

The model validation returned `True`, confirming that the network passed its consistency check.


## 👩‍💻 Project Information

**Project Name:** CardioCare – Smart Cardiovascular Disease Risk Assessment System

**Domain:** Data Science | Machine Learning | Healthcare Analytics

**Application:** Streamlit Web Application

**Model:** Discrete Bayesian Network

