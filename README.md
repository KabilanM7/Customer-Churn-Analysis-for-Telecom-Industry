Customer Churn Analysis for Telecom Industry

Project objective
Analyze telecom customer data, predict which customers may churn, group customers into
At Risk / Loyal / Dormant segments, and recommend retention actions.

Important dataset note
`data/telecom_churn_sample.csv` is a **synthetic educational dataset** created for this
starter project. It is not real telecom customer data. For your final internship submission,
you can replace it with a public telecom churn dataset (for example, IBM Telco Customer Churn)
after checking its usage terms. Keep the column names or update the script accordingly.

Tools
- Python: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
- SQL: SQLite (included with Python)
- Model explanation: permutation feature importance (SHAP can be added optionally)

Setup (Windows)
1. Install Python 3.10 or newer.
2. Open Command Prompt in this project folder.
3. Run: `py -m venv .venv`
4. Run: `.venv\\Scripts\\activate`
5. Run: `pip install -r requirements.txt`
6. Run: `python src/churn_analysis.py`

Run in Jupyter Notebook
1. Run `pip install -r requirements.txt`
2. Run `jupyter notebook`
3. Open `notebooks/Customer_Churn_Analysis.ipynb`
4. Run the cells from top to bottom.

Project workflow
1. Load and inspect the dataset.
2. Check missing values and duplicates.
3. Explore churn distribution and customer patterns.
4. Store data in SQLite and run SQL aggregation queries.
5. Train and evaluate a Logistic Regression classification model.
6. Generate churn probabilities, customer segments, and feature importance.
7. Save outputs in the `outputs/` folder.

Output files
- `churn_predictions.csv`: churn probability and predicted class per customer
- `customer_segments.csv`: At Risk / Loyal / Dormant segment
- `model_metrics.txt`: accuracy, precision, recall, F1 and ROC-AUC
- `churn_by_contract.png`: churn rate by contract
- `feature_importance.png`: permutation feature importance

Interpretation cautions
This is a learning project. A prediction is not proof that a customer will leave.
Do not use synthetic-demo metrics as evidence of real telecom business performance.
Review false negatives and false positives, and explain the limitations in your report.

Suggested final report sections
Introduction, Abstract, Tools Used, Steps Involved, Results/Insights, Recommendations,
Limitations, Conclusion. Keep the PDF report within the internship's 2-page limit.
