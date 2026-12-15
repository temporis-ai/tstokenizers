'''
python -m tstokenizers.compute_quantiles \
  --input-path=path \
  --output-path=quantiles.csv
'''

import argparse
import pandas as pd

def compute_quantiles(input_path, output_path):
    df = pd.read_csv(input_path, index_col='timestamp', float_precision='round_trip')
    quantiles = df.quantile([0, 0.01, 0.99, 1])
    quantiles.to_csv(output_path, index_label='quantile')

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
    return parser.parse_args()

def main():
    args = parse_args()
    compute_quantiles(args.input_path, args.output_path)

if __name__ == '__main__':
    main()
