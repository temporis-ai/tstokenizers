'''
python -m tstokenizers.serialize_time_series \
  --input-path=path \
  --output-path=path \
  --quantiles-path=path \
  --patch-len=8 \
  --patch-spacing=480 \
  --quant-scale=100
'''

from tstokenizers.codebook import CHUNK_SIZE
from tstokenizers.transforms import clip, normalize, quantize, to_text
import argparse
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

def serialize_time_series(input_path, output_path, quantiles_path, patch_len, patch_spacing, quant_scale):
    df = pd.read_csv(input_path, index_col='timestamp')
    quantiles = pd.read_pickle(quantiles_path)
    df = clip(df, quantiles)
    df = normalize(df, quantiles)
    index = df.index

    values = df[quantiles.columns].to_numpy()
    values = make_windows(values, patch_len, patch_spacing)
    values = values.transpose(0, 2, 1)
    values = quantize(values, quant_scale)
    values = values.transpose(0, 2, 1)
    values = values.reshape(values.shape[0], -1)
    texts = [to_text(v) for v in values]

    # One row per patch: the timestamp of its first point, and its text
    table = pa.table({
        'timestamp': pa.array(index[:len(texts)]),
        'text': pa.array(texts, type=pa.string()),
    })
    config = {
        'patch_len': patch_len,
        'patch_spacing': patch_spacing,
        'quant_scale': quant_scale,
        'patch_text_len': patch_len * len(quantiles.columns) * CHUNK_SIZE,
        'quantiles': quantiles.to_dict(orient='split'),
    }
    table = table.replace_schema_metadata({'tstokenizers': json.dumps(config)})
    pq.write_table(table, output_path)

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
        '--quant-scale',
        type=float,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    serialize_time_series(args.input_path, args.output_path, args.quantiles_path, args.patch_len, args.patch_spacing, args.quant_scale)

if __name__ == '__main__':
    main()
