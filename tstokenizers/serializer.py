from .transforms import *
import pandas as pd

class Serializer:
    def __init__(self, quantiles, patch_len, quantization_scale):
        self.quantization_scale = quantization_scale
        self.patch_len = patch_len
        self.quantiles = quantiles
        self.columns = quantiles.columns
        self.num_columns = len(quantiles.columns)

    def encode(self, df):
        df = clip(df, self.quantiles)
        df = normalize(df, self.quantiles)
        patches = df[self.columns].to_numpy()
        patches = patches.reshape(-1, self.patch_len, self.num_columns)
        patches = patches.transpose(0, 2, 1)
        patches = quantize(patches, self.quantization_scale)
        patches = patches.transpose(0, 2, 1)
        patches = patches.reshape(-1)
        text = to_text(patches)
        return text

    def decode(self, text):
        patches = from_text(text)
        patches = patches.reshape(-1, self.patch_len, self.num_columns)
        patches = patches.transpose(0, 2, 1)
        patches = dequantize(patches, self.quantization_scale)
        patches = patches.transpose(0, 2, 1)
        patches = patches.reshape(-1, self.num_columns)
        df = pd.DataFrame(patches, columns=self.columns)
        df = denormalize(df, self.quantiles)
        return df

    def patch_text_len(self):
        return self.patch_len * self.num_columns * CODE_LEN
