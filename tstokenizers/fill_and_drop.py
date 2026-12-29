'''
python -m tstokenizers.fill_and_drop \
  --csv-path=path \
  --output-path=path \
  --base-interval=number \
  --fill-limit=number
'''

import argparse
import numpy as np
import pandas as pd

def fill_and_drop(csv_path, output_path, base_interval, fill_limit):
    df = pd.read_csv(csv_path, index_col='timestamp', float_precision='round_trip')
    indices = np.flatnonzero(df.index.diff() > fill_limit)
    firsts, lasts = df.index[np.r_[0, indices]], df.index[np.r_[indices, len(df)] - 1]
    ranges = [pd.RangeIndex(first, last + 1, base_interval) for first, last in zip(firsts, lasts)]
    df = df.reindex(ranges[0].append(ranges[1:])).ffill().dropna()
    df.to_csv(output_path, index_label='timestamp')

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
        '--base-interval',
        type=int,
    )
    parser.add_argument(
        '--fill-limit',
        type=int,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    fill_and_drop(args.csv_path, args.output_path, args.base_interval, args.fill_limit)

if __name__ == '__main__':
    main()
