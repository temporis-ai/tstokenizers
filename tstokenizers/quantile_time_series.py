'''
python -m tstokenizers.quantile_time_series \
  --input-path=path \
  --output-path=path
'''

import argparse
import pandas as pd

def quantile_time_series(input_path, output_path):
    df = pd.read_csv(input_path, index_col='timestamp')
    quantiles = df.quantile([0, 0.01, 0.99, 1])
    quantiles.to_csv(output_path)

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
    quantile_time_series(args.input_path, args.output_path)

if __name__ == '__main__':
    main()
