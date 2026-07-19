**Corporate Bankruptcy Prediction —  using Boruta & XGBoost**
(DATASET = https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction)
________________________________________
**OVERVIEW**
•This project predicts corporate bankruptcy using the Taiwan Bankruptcy dataset. The dataset contains 6819 companies with 95 financial ratios. 
•The target carriable is binary i.e. 1 means the company went bankrupt, 0 means It remained healthy. The dataset is highly imbalanced with only 3.2% bankruptcy cases.
**TARGET VARIABLE**
The column Bankrupt is the target.
1 = company went bankrupt
0 = company is healthy
The model learns from financial ratios to predict whether a company is at risk of bankruptcy or not.
**FEATURE COLUMNS (95 FINANCIAL RATIOS)**
The 95 features are financial indicators from company balance sheets, income statements, and cash flow statements. They are grouped into these categories:
•	Profitability Ratios: ROA, Gross Margin, Operating Profit Rate
•	Leverage Ratios: Debt Ratio, Liability to Equity
•	Liquidity Ratios: Current Ratio, Quick Ratio
•	Activity Ratios: Asset Turnover, Inventory Turnover
•	Growth Ratios: EPS Growth, Net Value Growth
Metric	    Value
AUC	        0.9915
Recall	    98.5%
Precision	90.97%
Accuracy	94.16%
F1-Score	94.58%
**BUSINESS IMPACT**
The model caught 131 out of 133 bankrupt companies. Only 2 bankrupt companies were missed. This means if 133 companies applied for a loan, the bank could reject 131 risky ones and prevent significant losses
**CLASS IMBALANCE HANDLING**
The dataset has only 3.2% bankruptcy cases. SMOTE was used to create new synthetic samples of the minority class instead of removing samples from the majority class. This is called oversampling.
UnderSampling was not used because it would delete 96% of the data and could cause information loss. SMOTE kept all healthy companies and generated new bankruptcy samples increasing the model’s learning.
**FEATURE SELECTION WITH BORUTA**
•	Boruta was applied to identify the most relevant financial indicators. Boruta compare each feature importance with randomly generated shadow features.
•	Features that perform better than shadows are marked as important. This reduced noise, improves model interpretability, and helps focus on key risk indicators like debt ratio, ROA and current ratio.
**DATA CLEANING**
•	Missing values were handled using median for numeric columns and mode for categorical columns.
•	Columns with more than 60% missing values were dropped. After cleaning, the data became ready for modeling

**WHY XGBOOST WAS CHOSEN**
•	XGBoost is an ensemble method that builds multiple trees sequentially. Each new tree corrects the mistakes of the previous tree. 
•	It handles non-linear relationships well, is robust to outliers, and performs better than Logistic Regression on complex financial data. XGBoost also provides feature importance, which helps with interpretability.

**TOOLS USED**
PySpark, Azure Databricks, XGBoost, Boruta, SMOTE, MLflow, Python, Pandas

**🔗 Connect with Me**
[LinkedIn Profile] | [Email]
[https://www.linkedin.com/in/jatin-kumar-5488ab16a] | [jk251198@gmail.com]