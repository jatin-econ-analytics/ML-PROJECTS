**LOAN DEFAULT PREDICTION – XGBOOST**
(DATASET = https://www.kaggle.com/datasets/ethon0426/lending-club-20072020q1)
**OVERVIEW**
•	Built an XGBoost model on 2.9 million loan records using PySpark on Azure Databricks. The dataset contains loan information with various borrower attributes. 
•	The goal was to predict whether a borrower would default on a loan.
**TARGET VARIABLE**
•	‘Default’ column is the target
•	1 = borrower defaults on loan
•	0 = borrower paid back fully
•	The model learns from borrower attributes and loan characteristics to predict default risk.
**FEATURES COLUMNS**
82 numeric features were used for training. These includes:
•	Loan amount, funded amount, installment
•	Annual income, debt to income ratio
•	Past delinquencies, credit inquiries
•	Revolving balance, credit utilization
•	Number of open accounts, total accounts
•	Payment history, recovery amounts
**MODEL PERFORMANCE**

| Metric        | Value |
| AUC-ROC | 0.9991 |
| Recall        | 96.69% |
| Precision   | 99.96% |
| F1-Score   | 98.30% |
**BUSINESS IMPACT**
•	The model caught 69,647 out of 72,032 default loans. 
•	Only 2385 defaults were missed. With an average loan amount of Rs10,000, the model prevented approximately Rs 69.97 crore in losses. 
•	Only 29 genuine customers were incorrectly flagged as default.
**DATA CLEANING**
•	Data cleaning was performed on 141 columns. Missing values were handled using median imputation for numeric columns and mode imputation for categorical columns.
•	 Columns with more than 60% missing values were dropped. Duplicate rows were removed to ensure data quality.
**WHY XGBOOST WAS CHOSEN**
•	XGBoost is an ensemble method that builds multiple trees sequentially. Each new tree corrects the mistakes of the precious ones.
•	 It handles the non-linear relationships well, is robust to outliers, and performs better than Logistic Regression on complex financial data. 
•	XGBoost also provides feature importance, which helps with interpretability.
**CONFUSION MATRIX EXPLAINED**
1)	TRUE NEGATIVE(TN) = 513,072
•	This means that the model labeled the customer as genuine and it was truly genuine.
•	The model correctly identified 513072 borrowers who paid back their loans as “No Default”.
•	These borrowers were not flagged incorrectly. They were not bothered by the bank.

2) FALSE POSTITIVE (FP)= 29
•	This means that model identified borrower as defaulter, but actually he is not. The model flagged 29 borrowers as "Default" when they actually paid back their loans. These borrowers may have been rejected for future loans or faced higher interest rates. The bank lost potential interest income from these 29 customers.
3)	FALSE NEGATIVE(FN) = 2385
•	This means that the model labeled borrowers as genuine but they were defaulters.
•	The model missed 2385 borrowers who actually defaulted and labeled them as “No Default”. 
•	The bank gave loans to these 2385 risky borrowers. if the average loan amount is Rs 10000, the bank lost Rs 2.38 crore.
4)	TRUE POSITIVE (TP) = 69,647
•	This means the model correctly identified 69647 borrowers who defaulted as “default”. The bank rejected these 69647 risky borrowers. 
•	If the average loan amount is Rs 10,000, the bank prevented Rs 69.64 crore in losses.
**TOOLS USED**
PySpark, Azure Databricks, XGBoost, Azure ML, python
**🔗 Connect with Me**
[LinkedIn Profile] | [Email]
[https://www.linkedin.com/in/jatin-kumar-5488ab16a] | [jk251198@gmail.com]
