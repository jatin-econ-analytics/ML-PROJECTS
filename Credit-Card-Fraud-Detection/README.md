**CREDIT CARD FRAUD DETECTION — AZURE ML, PYTHON**
(DATSET = https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
**OVERVIEW**
•	The project detects fraudulent credit card transactions using a **Random Forest model**. The dataset is downloaded from Kaggle containing 284,807 anonymous transactions made by European cardholders in September 2013. 
•	And it was found that only 0.17% of transactions are fraudulent making the dataset highly imbalanced.

**TARGET VARIABLE**
The column ‘Class’ is the target variable which is encoded as
•	0 = Genuine transaction
•	1= Fraud transaction
The model learns the pattern from the empirical data to predict whether a new transaction is fraud or genuine.

**Feature Columns (V1 to V28)**
•	These columns are the result of PCA (Principal Component Analysis) that is a dimensionality reduction technique that reduces the correlation between the variables and protects the sensitive customer information.
•	The values are numeric and represent different aspects of a transaction, such as transaction amount, location, time, and merchant category.
•	Time = seconds elapsed between the transaction and the first transaction in the dataset
•	V1 to v28 = PCA components
•	Amount = transaction amount

**Model Performance**
Metric	Value
AUC	0.9609
Recall (fraud)	77%
Precision (fraud)	89%

z**DATA CLEANING**
We performed data cleaning starting with checking for the null values and duplicated rows and columns. We removed 1081 duplicate rows to ensure data quality. All the columns were numeric, so encoding wasn’t required.

**HOW WE HANDLED CLASS IMBALANCE**
•	The dataset had only 0.17% fraud transactions. To fix this we used SMOTE (Synthetic Minority Over Sampling Technique). SMOTE creates new synthetic fraud samples instead of removing genuine ones. This is called Oversampling.
•	We didn’t use undersampling because that would remove 99% of the data and cause information loss.
•	The model catches 77% of fraudulent transactions, missing 23% of frauds.
•	Precision is 89% and 11% of fraud alerts are false positive.
•	The trade off is intentional: RECALL is prioritized over PRECISION because missing a fraud costs real money, while fraud positives can be reviewed manually.
•	The AUC improved from 0.9522 to 0.9609 after removing duplicates 0 indicating better overall model performance.

**TECHNIQUES USED**
•	SMOTE for oversampling the minority class
•	Random Forest with 100 decision trees
•	Train-test-split with 80% training and 20% testing
•	Model registered on Azure ML registry

**CONFUSION MATRIX EXPLAINED**
1)	True Negatives (TN) = 56,642
This means the model has labeled them as genuine and they were actually genuine. The customers were not bothered unnecessarily. Their transactions went through smoothly.
2)	False positive (FN) = 9
This means the model labeled them as fraud but actually they were not fraud. They were genuine. The customers may have faced a declined transaction or a fraud alert. But here the bank didn’t lose the money. The model should seek to minimize this.
3)	False negative (FN) = 22 
This means that the model labeled them as not fraud (genuine), but they were actually fraud. These 22 frauds remained undetected. This causes actual money losses. Model should always seek to minimize this.
4)	True positive (TP) = 73
This means that the model has labeled them as fraud but they were actually fraud. This is a good thing. The bank has stopped 3 frauds by correctly identifying them.

 **TOOLS USED**
Azure Machine Leaning, Scikit-learn, SMOTE, Power BI, Python, Pandas, NumPy
Connect
LinkedIn | email
[https://www.linkedin.com/in/jatin-kumar-5488ab16a] | [jk251198@gmail.com]

