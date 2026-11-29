'''
python fill_and_drop.py \
  --input_path=path \
  --output_path=path \
  --fill_limit=300
'''

import argparse
import pandas as pd

def fill_and_drop(input_path, output_path, fill_limit):
    df = pd.read_csv(input_path, index_col='timestamp')
    inactive = df.isna().all(axis=1)
    positions = pd.Series(range(len(df)), df.index).mask(inactive)
    distances = positions.bfill() - positions.ffill()
    df.loc[distances <= fill_limit].ffill().dropna().to_csv(output_path)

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
        '--fill_limit',
        type=int,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    fill_and_drop(args.input_path, args.output_path, args.fill_limit)

if __name__ == '__main__':
    main()
