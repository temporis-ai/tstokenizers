'''
python -m tstokenizers.compute_log_diffs \
  --input-path=path \
  --output-path=path \
  --patch-spacing=480
'''

import argparse
import numpy as np
import pandas as pd

def compute_log_diffs(input_path, output_path, patch_spacing):
    df = pd.read_csv(input_path, index_col='timestamp', float_precision='round_trip')
    df = np.log1p(df.pct_change(patch_spacing).iloc[patch_spacing:])
    df.to_csv(output_path)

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
        '--patch-spacing',
        type=int,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    compute_log_diffs(args.input_path, args.output_path, args.patch_spacing)

if __name__ == '__main__':
    main()
