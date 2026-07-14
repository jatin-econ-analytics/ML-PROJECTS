# Loan Default Prediction using PySpark & Azure Databricks

## 📌 Project Overview
- Built a credit risk prediction system on **2.9 million loan records**.
- Used **PySpark on Azure Databricks** for Big Data processing.
- Engineered 19 interpretable financial features.

## 📊 Model Performance
- **Model:** Logistic Regression (Threshold 0.3)
- **AUC:** 0.6869
- **Recall:** 96.19%
- **Impact:** Prevented ₹69.97 crore in losses.

## 💰 Financial Impact
- **Loss Prevented:** ₹69.97 crore (assuming avg. loan amount ₹10,000)
- **Defaults Caught:** 96.19% (69,972 out of 72,744)
- **Defaults Missed:** Only 2,772 (3.81% missed)

## ⚖️ Trade-off Analysis
| Metric | Value | Meaning |
|--------|-------|---------|
| Recall | 96.19% | Bank catches 96 out of 100 default loans |
| Precision | 13.95% | 14 out of 100 flagged as default are actually default |

**Why this trade-off is acceptable:**
- False Negative (Default Missed): Bank loses entire loan amount (₹10,000/loan)
- False Positive (Genuine Rejected): Bank loses interest income, principal is safe

> Banks prioritize **recall** over precision because a missed default is **10x more costly**.

## 🎯 Threshold Selection
- **Threshold = 0.3** (vs default 0.5)
- Lower threshold catches more defaults — bank's primary goal

## 📁 Files
- `credit_risk_modeling.ipynb`: PySpark notebook with code.
- `laon_default_score.py`: Scoring script.
- `requirements.txt`: Python dependencies.

## 🔗 Connect with Me
[LinkedIn Profile] | [Email]
[https://www.linkedin.com/in/jatin-kumar-5488ab16a] | [jk251198@gmail.com]