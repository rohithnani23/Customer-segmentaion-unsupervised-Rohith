# AI-Driven Customer Intelligence System for Strategic Business Decision Making

## 1. Problem Statement
A company has large volumes of customer data but lacks labeled information to identify:
- High-value customers
- Customers likely to churn
- Spending patterns
- Customer response to offers

This project uses unsupervised learning to segment customers and generate business insights.

---

## 2. Dataset Description
Dataset: Online Retail Dataset

Features:
- CustomerID
- InvoiceDate
- Quantity
- UnitPrice
- TotalAmount (derived)

The dataset contains transactional data without labels, making it suitable for unsupervised learning.

---

## 3. Algorithms Used
- KMeans Clustering
- DBSCAN
- Hierarchical Clustering
- Gaussian Mixture Model (GMM)

---

## 4. How to Run Project

Install dependencies:
```bash
pip install -r requirements.txt