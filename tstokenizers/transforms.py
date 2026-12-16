from .codebook import CODE_LEN, CODE_TO_VALUE, VALUE_TO_CODE
from scipy.fft import dct, idct
import numpy as np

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
