'''
python -m tstokenizers.fill_and_drop \
  --csv-path=path \
  --output-path=path \
  --base-interval=number \
  --fill-limit=number
'''

from .transforms import fill_small_gaps
import argparse
import pandas as pd

def fill_and_drop(csv_path, output_path, base_interval, fill_limit):
    df = pd.read_csv(csv_path, index_col='timestamp', float_precision='round_trip')
    df = fill_small_gaps(df, base_interval, fill_limit)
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
