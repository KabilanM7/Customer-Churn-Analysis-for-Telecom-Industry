-- Telecom Customer Churn Analysis: example SQL queries
-- Run these after importing telecom_churn_sample.csv into a table named customers.

-- 1. Overall churn rate
SELECT ROUND(AVG(churn) * 100, 2) AS churn_percentage
FROM customers;

-- 2. Churn by contract type
SELECT contract_type,
       COUNT(*) AS total_customers,
       ROUND(AVG(churn) * 100, 2) AS churn_percentage
FROM customers
GROUP BY contract_type
ORDER BY churn_percentage DESC;

-- 3. Average monthly charges by churn status
SELECT churn,
       COUNT(*) AS customer_count,
       ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges
FROM customers
GROUP BY churn;

-- 4. Customers with many complaints
SELECT customer_id, complaints_last_3m, monthly_charges, contract_type, churn
FROM customers
WHERE complaints_last_3m >= 2
ORDER BY complaints_last_3m DESC;

-- 5. Tenure group analysis
SELECT
  CASE
    WHEN tenure_months <= 6 THEN '0-6 months'
    WHEN tenure_months <= 12 THEN '7-12 months'
    WHEN tenure_months <= 24 THEN '13-24 months'
    ELSE '25+ months'
  END AS tenure_group,
  COUNT(*) AS customers,
  ROUND(AVG(churn) * 100, 2) AS churn_percentage
FROM customers
GROUP BY tenure_group
ORDER BY customers DESC;
