'''
python -m tstokenizers.compute_log_diff \
  --csv-path=path \
  --output-path=path \
  --patch-spacing=number
'''

import argparse
import numpy as np
import pandas as pd

def compute_log_diff(csv_path, output_path, patch_spacing):
    df = pd.read_csv(csv_path, index_col='timestamp', float_precision='round_trip')
    df = np.log1p(df.pct_change(patch_spacing, fill_method=None).iloc[patch_spacing:])
    df.to_csv(output_path)

def parse_args():
    parser = argparse.ArgumentParser(prog='tstokenizers compute-log-diff')
    parser.add_argument(
        '--csv-path',
        type=str,
        required=True,
        help='Input CSV with a timestamp column',
    )
    parser.add_argument(
        '--output-path',
        type=str,
        required=True,
        help='Output CSV of log differences',
    )
    parser.add_argument(
        '--patch-spacing',
        type=int,
        required=True,
        help='Number of rows between the observations being compared',
    )
    return parser.parse_args()

def main():
    args = parse_args()
    compute_log_diff(args.csv_path, args.output_path, args.patch_spacing)

if __name__ == '__main__':
    main()
