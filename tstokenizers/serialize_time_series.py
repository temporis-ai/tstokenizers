'''
python -m tstokenizers.serialize_time_series \
  --input-path=path \
  --output-path=path \
  --quantiles-path=quantiles.csv \
  --patch-len=number \
  --patch-spacing=number \
  --quantization-scale=number
'''

from datasets import Dataset
from tstokenizers.transforms import clip, normalize, quantize, to_text
import argparse
import json
import numpy as np
import pandas as pd

def serialize_time_series(input_path, output_path, quantiles_path, patch_len, patch_spacing, quantization_scale):
    df = pd.read_csv(input_path, index_col='timestamp', float_precision='round_trip')
    quantiles = pd.read_csv(quantiles_path, index_col='quantile', float_precision='round_trip')

    df = clip(df, quantiles)
    df = normalize(df, quantiles)
    values = df[quantiles.columns].to_numpy()
    values = make_windows(values, patch_len, patch_spacing)
    values = values.transpose(0, 2, 1)
    values = quantize(values, quantization_scale)
    values = values.transpose(0, 2, 1)
    values = values.reshape(values.shape[0], -1)
    texts = [to_text(v) for v in values]

    dataset = Dataset.from_dict({'timestamp': df.index[:len(texts)].to_numpy(), 'patch_text': texts})
    dataset.save_to_disk(output_path)

    config = {
        'patch_len': patch_len,
        'patch_spacing': patch_spacing,
        'quantization_scale': quantization_scale,
    }
    with open(f'{output_path}/metadata.json', 'w') as f:
        json.dump(config, f, indent=2)

def make_windows(values, window, spacing):
    starts = np.arange(0, len(values) - (window - 1) * spacing)
    indices = starts[:, None] + np.arange(window) * spacing
    return values[indices]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input-path',
        type=str,
    )
    parser.add_argument(
        '--output-path',
        type=str,
    )
    parser.add_argument(
        '--quantiles-path',
        type=str,
    )
    parser.add_argument(
        '--patch-len',
        type=int,
    )
    parser.add_argument(
        '--patch-spacing',
        type=int,
    )
    parser.add_argument(
        '--quantization-scale',
        type=float,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    serialize_time_series(args.input_path, args.output_path, args.quantiles_path, args.patch_len, args.patch_spacing, args.quantization_scale)

if __name__ == '__main__':
    main()
