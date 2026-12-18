'''
python -m tstokenizers.serialize_time_series \
  --input-path=path \
  --output-path=path \
  --quantiles-path=quantiles.csv \
  --patch-len=number \
  --patch-spacing=number \
  --quantization-scale=number \
  --num-proc=number
'''

from datasets import Dataset
from tstokenizers.transforms import clip, normalize, quantize, to_text
import argparse
import pandas as pd

def serialize_time_series(input_path, output_path, quantiles_path, patch_len, patch_spacing, quantization_scale, num_proc):
    window, spacing = patch_len, patch_spacing
    df = pd.read_csv(input_path, index_col='timestamp', float_precision='round_trip')
    quantiles = pd.read_csv(quantiles_path, index_col='quantile', float_precision='round_trip')

    df = clip(df, quantiles)
    df = normalize(df, quantiles)
    array = df[quantiles.columns].to_numpy()
    def process(example, index):
        values = array[index:index + window * spacing:spacing]
        values = values.transpose(1, 0)
        values = quantize(values, quantization_scale)
        values = values.transpose(1, 0)
        values = values.reshape(-1)
        example['patch_text'] = to_text(values)
        return example

    length = len(df) - (window - 1) * spacing
    timestamps = df.index[:length]
    def generate():
        for timestamp in timestamps:
            yield {'timestamp': timestamp}

    Dataset.from_generator(generate).map(process, with_indices=True, num_proc=num_proc).save_to_disk(output_path)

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
    parser.add_argument(
        '--num-proc',
        type=int,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    serialize_time_series(args.input_path, args.output_path, args.quantiles_path, args.patch_len, args.patch_spacing, args.quantization_scale, args.num_proc)

if __name__ == '__main__':
    main()
