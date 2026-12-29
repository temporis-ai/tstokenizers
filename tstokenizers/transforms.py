from .codebook import CODE_LEN, CODE_TO_VALUE, VALUE_TO_CODE
from scipy.fft import dct, idct
import numpy as np
import pandas as pd

def fill_small_gaps(df, base_interval, fill_limit):
    if df.empty:
        return df
    indices = np.flatnonzero(df.index.diff() > fill_limit)
    firsts, lasts = df.index[np.r_[0, indices]], df.index[np.r_[indices, len(df)] - 1]
    ranges = [pd.RangeIndex(first, last + 1, base_interval) for first, last in zip(firsts, lasts)]
    return df.reindex(ranges[0].append(ranges[1:])).ffill().dropna()

def clip(df, quantiles):
    bounds = quantiles.reindex([0, 1])
    return df.clip(bounds.loc[0], bounds.loc[1], axis=1)

def normalize(df, quantiles):
    p1 = quantiles.loc[0.01]
    p99 = quantiles.loc[0.99]
    return (df - p1) / (p99 - p1) * 2 - 1

def denormalize(df, quantiles):
    p1 = quantiles.loc[0.01]
    p99 = quantiles.loc[0.99]
    return (df + 1) / 2 * (p99 - p1) + p1

def quantize(values, scale):
    values = dct(values, norm='ortho')
    values = np.rint(values * scale).astype(int)
    return values

def dequantize(values, scale):
    values = values / scale
    values = idct(values, norm='ortho')
    return values

def to_text(values):
    return ''.join(VALUE_TO_CODE[v] for v in values)

def from_text(text):
    return np.array([CODE_TO_VALUE[text[i:i+CODE_LEN]] for i in range(0, len(text), CODE_LEN)])
