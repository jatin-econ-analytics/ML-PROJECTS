# Credit Card Fraud Detection using Azure ML

## 📌 Project Overview
- Built a machine learning model to detect fraudulent credit card transactions.
- Dataset: **284,807** transactions (0.17% fraud) from Kaggle.
- Addressed class imbalance using **SMOTE**.
- Deployed as real-time REST API on Azure ML.

## 📊 Model Performance
- **Model:** Random Forest with SMOTE
- **Precision:** 93%
- **Recall:** 85%
- **AUC:** 0.95

## 💰 Business Impact
- **SMOTE Improvement:** Recall 74% → 85% (+11%)
- **False Negatives Reduced:** 25 → 15 (40% reduction)
- **Loss Prevented:** ₹1 lakh+ (avg. fraud transaction ₹10,000)
- **True Positives:** 73 → 83 frauds caught (+10 additional frauds detected)

## ⚖️ Trade-off Analysis
| Metric | Without SMOTE | With SMOTE | Change |
|--------|--------------|------------|--------|
| Recall | 74% | 85% | ✅ +11% |
| Precision | 96% | 93% | ⚠️ -3% |
| False Negatives | 25 | 15 | ✅ -40% |

**Why this trade-off is acceptable for banks:**
- False Negative (Fraud Missed): Bank loses entire transaction amount 💸
- False Positive (Genuine Blocked): Customer temporarily inconvenienced, money is safe

> Banks prioritize **recall** over precision because a missed fraud is **costly** than a genuine customer being temporarily blocked.

## 🎯 SMOTE Strategy
- Created new synthetic fraud samples to balance data
- Result: Model learned better fraud patterns without overfitting
- Impact: 40% reduction in missed frauds

## 📁 Files
- `fraud-detection-model.ipynb`: Jupyter notebook with code.
- `score.py`: Script for real-time predictions.

## 🔗 Connect with Me
[LinkedIn Profile] | [Email]
[https://www.linkedin.com/in/jatin-kumar-5488ab16a] | [jk251198@gmail.com]