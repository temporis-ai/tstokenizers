from scipy.fft import dct, idct
import numpy as np

def normalize(df, quantiles):
    p1 = quantiles.loc[0.01]
    p99 = quantiles.loc[0.99]
    return (df - p1) / (p99 - p1) * 2 - 1

def denormalize(df, quantiles):
    p1 = quantiles.loc[0.01]
    p99 = quantiles.loc[0.99]
    return (df + 1) / 2 * (p99 - p1) + p1

def quantize(values, scale, offset):
    values = dct(values, norm='ortho')
    values = np.rint(values * scale).astype(int) + offset
    return values

def dequantize(values, scale, offset):
    values = (values - offset) / scale
    values = idct(values, norm='ortho')
    return values

def to_text(values):
    values = values + 2048 * (values >= 0xD800)
    text = ''.join(chr(v) for v in values)
    return text

def from_text(text):
    values = np.array([ord(c) for c in text])
    values = values - 2048 * (values >= 0xE000)
    return values
