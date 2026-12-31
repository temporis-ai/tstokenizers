'''
python -m tstokenizers.compute_quantiles \
  --csv-path=path \
  --output-path=quantiles.csv
'''

import argparse
import pandas as pd

def compute_quantiles(csv_path, output_path):
    df = pd.read_csv(csv_path, index_col='timestamp', float_precision='round_trip')
    quantiles = df.quantile([0, 0.01, 0.99, 1])
    quantiles.to_csv(output_path, index_label='quantile')

def parse_args():
    parser = argparse.ArgumentParser(prog='tstokenizers compute-quantiles')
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
        help='Output CSV of column quantiles',
    )
    return parser.parse_args()

def main():
    args = parse_args()
    compute_quantiles(args.csv_path, args.output_path)

if __name__ == '__main__':
    main()
