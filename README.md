# Fake_Job_Detection

# 📘 **Fake Job Posting Detector (NLP + Machine Learning)**

This project identifies whether a job posting is **real** or **fake** using Natural Language Processing (NLP) and Logistic Regression. It is built using Python, scikit-learn, TF-IDF vectorization, and deployed as an interactive Streamlit web app.

---

## 🚀 **Project Motivation**

Fake job postings are becoming increasingly common on platforms like Internshala, LinkedIn, and Naukri.  
After personally facing a suspicious job posting, I wanted to build an end-to-end ML solution that can **automatically detect scam job posts** using text analysis.

---

## 📂 **Dataset**

- **Dataset:** Real vs Fake Job Postings Dataset  
- **Size:** ~18,000 job posts  
- **Target column:** `fraudulent`  
  - `0` → Real  
  - `1` → Fake  
- **Class imbalance:**  
  - 95% real  
  - 5% fake  

---

## 🧹 **Data Preprocessing**

1. Selected relevant columns:  
   `title`, `company_profile`, `description`, `requirements`, `fraudulent`
2. Filled missing values with empty strings.
3. Combined all text into a single column:

   
   text = title + company_profile + description + requirements


4. Used stratified train-test split to maintain imbalance ratio.



## 🔤 **Feature Engineering**

Used **TF-IDF Vectorization**:

* `max_features = 10000`
* `stop_words = 'english'`

TF-IDF converts job posting text into numerical features for ML modeling.


## 🤖 **Model Used**

**Logistic Regression** with:

```python
class_weight = 'balanced'
max_iter = 300
```

### Why Logistic Regression?

* Works well with high-dimensional sparse text data
* Simple, fast, and explainable
* Supports class weighting for imbalanced datasets
* Performs strongly with TF-IDF features

---

## 📊 **Model Performance**

### **Classification Report**

* **Accuracy:** 97%
* **Fake class recall:** **87%**
* **Fake class F1-score:** 0.76

### **Confusion Matrix**

```text
Real predicted real: 3329
Real predicted fake: 74
Fake predicted fake: 151
Fake predicted real: 22
```

### What this means:

* The model correctly catches **87% of fake job postings**
* Very few scams slipped through
* High reliability despite extreme class imbalance

---

## 🌐 **Streamlit Web App**

A user-friendly Streamlit app was built so anyone can paste a job posting and get an instant prediction.

### Features:

* Paste job title + description + requirements
* Shows prediction: **Real / Suspicious**
* Displays fraud probability score
* Minimum text length validation
* Helpful warnings for suspicious patterns

### Run the app:

```bash
streamlit run app.py
```

---

## 📁 **Project Structure**

```text
Fake Job Posting Detector/
│── fake_job_postings.csv
│── model_training.ipynb
│── app.py
│── model.pkl
│── vectorizer.pkl
│── README.md
```

---

## 🧠 **Key Learnings**

* Handling highly imbalanced classification
* Text preprocessing & TF-IDF feature engineering
* Logistic Regression for NLP tasks
* Model evaluation beyond accuracy (recall for fraud detection)
* Saving/loading models with joblib
* Deploying ML models using Streamlit
* Debugging environment, path, and module issues during deployment

---

## 🔧 **Future Improvements**

* Try Linear SVC or RandomForest models
* Add keyword-based feature engineering
* Add SHAP explainability for prediction reasoning
* Collect more real-world scam job posts
* Deploy app on cloud (Render/Streamlit Cloud)

---

## 📌 **Resume Summary (Copy-Paste)**

**Fake Job Posting Detector — NLP & Machine Learning**

* Built an ML model to detect fraudulent job postings using TF-IDF and Logistic Regression.
* Cleaned and processed 18,000+ job descriptions, combined multiple fields, and handled severe class imbalance using class weighting.
* Achieved **97% accuracy** and **0.87 recall** for fake postings.
* Deployed a Streamlit app allowing users to paste job descriptions for real-time fraud detection with probability scoring.

```
::contentReference[oaicite:0]{index=0}
```
