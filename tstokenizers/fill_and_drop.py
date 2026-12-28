'''
python -m tstokenizers.fill_and_drop \
  --csv-path=path \
  --output-path=path \
  --fill-limit=number
'''

import argparse
import pandas as pd

def fill_and_drop(csv_path, output_path, fill_limit):
    df = pd.read_csv(csv_path, index_col='timestamp', float_precision='round_trip')
    inactive = df.isna().all(axis=1)
    positions = pd.Series(range(len(df)), df.index).mask(inactive)
    distances = positions.bfill() - positions.ffill()
    df.loc[distances <= fill_limit].ffill().dropna().to_csv(output_path)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--csv-path',
        type=str,
    )
    parser.add_argument(
        '--output-path',
        type=str,
    )
    parser.add_argument(
        '--fill-limit',
        type=int,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    fill_and_drop(args.csv_path, args.output_path, args.fill_limit)

if __name__ == '__main__':
    main()
