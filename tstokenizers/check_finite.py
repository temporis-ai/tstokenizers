"""Check the CSV consumed by quantile computation and serialization."""

import argparse
import csv
import math
from pathlib import Path


def check_finite(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if header.count('timestamp') != 1 or len(header) < 2:
            raise ValueError('expected a timestamp column and at least one value column')
        count = 0
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f'line {reader.line_num}: wrong number of fields')
            for name, value in zip(header, row):
                if not value.strip():
                    raise ValueError(f'line {reader.line_num}, column {name}: empty cell')
                if name == 'timestamp':
                    continue
                try:
                    number = float(value)
                except ValueError:
                    raise ValueError(
                        f'line {reader.line_num}, column {name}: expected a number'
                    ) from None
                if not math.isfinite(number):
                    raise ValueError(f'line {reader.line_num}, column {name}: nonfinite value')
            count += 1
        if not count:
            raise ValueError('no data rows')
        return count


def main():
    parser = argparse.ArgumentParser(prog='tstokenizers check-finite', description=__doc__)
    parser.add_argument(
        '--csv-path',
        type=Path,
        required=True,
        help='Input CSV with a timestamp column',
    )
    args = parser.parse_args()
    try:
        count = check_finite(args.csv_path)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f'{args.csv_path}: {exc}\n')
    print(f'Checked {count} rows. All values are finite.')


if __name__ == '__main__':
    main()
