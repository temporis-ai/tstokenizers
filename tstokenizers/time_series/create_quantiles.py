'''
python create_quantiles.py \
  --input_path=path \
  --output_path=quantiles.pkl
'''

import argparse
import pandas as pd

def create_quantiles(input_path, output_path):
    df = pd.read_csv(input_path, index_col='timestamp')
    quantiles = df.quantile([0.01, 0.99])
    quantiles.to_pickle(output_path)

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
    return parser.parse_args()

def main():
    args = parse_args()
    create_quantiles(args.input_path, args.output_path)

if __name__ == '__main__':
    main()
