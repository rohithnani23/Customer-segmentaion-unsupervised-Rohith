import pandas as pd
import numpy as np

def load_data(path):
    df = pd.read_csv(path, encoding='ISO-8859-1')
    return df

def clean_data(df):
    # Remove missing CustomerID
    df = df.dropna(subset=['CustomerID'])

    # Remove negative/zero quantity
    df = df[df['Quantity'] > 0]

    # Remove negative price
    df = df[df['UnitPrice'] > 0]

    # Convert date
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    return df

def remove_outliers(df):
    q_low = df["Quantity"].quantile(0.01)
    q_high = df["Quantity"].quantile(0.99)

    df = df[(df["Quantity"] > q_low) & (df["Quantity"] < q_high)]
    return df