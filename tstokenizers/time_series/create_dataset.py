'''
export HF_HOME=

python create_dataset.py \
  --input_path=path \
  --output_path=path \
  --quantiles_path='quantiles.pkl' \
  --num_patches=21 \
  --patch_len=8 \
  --patch_spacing=480 \
  --scale=100 \
  --offset=100000
'''

from datasets import Dataset, DatasetDict
from transforms import normalize, quantize
import argparse
import json
import numpy as np
import pandas as pd

def create_dataset(input_path, output_path, quantiles_path, num_patches, patch_len, patch_spacing, scale, offset):
    df = pd.read_csv(input_path, index_col='timestamp')
    quantiles = pd.read_pickle(quantiles_path)
    df = normalize(df, quantiles)
    index = df.index

    values = df.to_numpy()
    values = make_windows(values, patch_len, patch_spacing)
    values = values.transpose(0, 2, 1)
    values = quantize(values, scale, offset)
    values = values.transpose(0, 2, 1)
    values = values + 2048 * (values >= 0xD800)
    assert 0 <= values.min() and values.max() <= 0x10FFFF
    values = values.astype(np.int32, order='C')
    values = values.reshape(values.shape[0], -1)

    kwargs = {'index': index, 'values': values, 'window': num_patches, 'spacing': patch_len * patch_spacing}
    dataset = Dataset.from_generator(generate_windows, gen_kwargs=kwargs)
    DatasetDict({'train': dataset}).save_to_disk(output_path)

    config = {
        'num_patches': num_patches,
        'patch_len': patch_len,
        'patch_spacing': patch_spacing,
        'scale': scale,
        'offset': offset,
    }
    with open(f'{output_path}/metadata.json', 'w') as f:
        json.dump(config, f, indent=2)
    quantiles.to_pickle(f'{output_path}/quantiles.pkl')

def make_windows(values, window, spacing):
    starts = np.arange(0, len(values) - (window - 1) * spacing)
    indices = starts[:, None] + np.arange(window) * spacing
    return values[indices]

def generate_windows(index, values, window, spacing):
    for start in range(0, len(values) - (window - 1) * spacing):
        indices = start + np.arange(window) * spacing
        frame = values[indices]
        frame = frame.reshape(-1)
        frame = frame.view(f'U{len(frame)}')
        yield {'timestamp': index[start], 'text': frame.item()}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input_path',
        type=str,
    )
    parser.add_argument(
        '--output_path',
        type=str,
    )
    parser.add_argument(
        '--quantiles_path',
        type=str,
    )
    parser.add_argument(
        '--num_patches',
        type=int,
    )
    parser.add_argument(
        '--patch_len',
        type=int,
    )
    parser.add_argument(
        '--patch_spacing',
        type=int,
    )
    parser.add_argument(
        '--scale',
        type=float,
    )
    parser.add_argument(
        '--offset',
        type=int,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    create_dataset(args.input_path, args.output_path, args.quantiles_path, args.num_patches, args.patch_len, args.patch_spacing, args.scale, args.offset)

if __name__ == '__main__':
    main()
