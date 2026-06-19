"""
Data preprocessing for IEEE-CIS / Sparkov fraud datasets.
Builds per-customer transaction sequences for model input.
"""
import pandas as pd
import numpy as np
from typing import Tuple, List


def build_transaction_sequences(
    df: pd.DataFrame,
    customer_col: str,
    time_col: str,
    feature_cols: List[str],
    label_col: str,
    seq_len: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each transaction, build a window of the N preceding transactions
    for the same customer. Returns (X, y) arrays.
    """
    df = df.sort_values([customer_col, time_col])
    X, y = [], []

    for _, group in df.groupby(customer_col):
        feats = group[feature_cols].values
        labels = group[label_col].values
        for i in range(seq_len, len(group)):
            X.append(feats[i - seq_len:i])
            y.append(labels[i])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
