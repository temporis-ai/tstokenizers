'''
python -m tstokenizers.check_params \
  --quantiles-path=quantiles.csv \
  --patch-len=number \
  --quantization-scale=number
'''

from .codebook import VALUE_TO_CODE
from .transforms import normalize
import argparse
import numpy as np
import pandas as pd
import sys

def check_params(quantiles_path, patch_len, quantization_scale):
    if not patch_len > 0:
        sys.exit(f'invalid: patch_len must be positive, got {patch_len}')
    if not quantization_scale > 0:
        sys.exit(f'invalid: quantization_scale must be positive, got {quantization_scale}')

    quantiles = pd.read_csv(quantiles_path, index_col='quantile', float_precision='round_trip')
    missing = [q for q in [0, 0.01, 0.99, 1] if q not in quantiles.index]
    if missing:
        sys.exit(f'invalid: missing quantiles {missing}')
    # compute_quantiles leaves the min or max empty when the data has an infinity
    finite = np.isfinite(quantiles.loc[[0, 0.01, 0.99, 1]]).all()
    if not finite.all():
        sys.exit(f'invalid: empty or infinite quantiles in columns {list(finite.index[~finite])}')
    spread = quantiles.loc[0.99] > quantiles.loc[0.01]
    if not spread.all():
        sys.exit(f'invalid: 0.99 quantile not above 0.01 quantile in columns {list(spread.index[~spread])}')

    # The DCT is orthonormal, so no coefficient exceeds sqrt(patch_len) * max|z|
    limit = min(max(VALUE_TO_CODE), -min(VALUE_TO_CODE))
    max_abs = normalize(quantiles.loc[[0, 1]], quantiles).abs().max()
    max_scales = limit / (np.sqrt(patch_len) * max_abs)
    for column, max_scale in max_scales.items():
        status = 'ok' if quantization_scale <= max_scale else 'unsafe'
        print(f'{column}: {status}, max_scale={max_scale}')
    if quantization_scale > max_scales.min():
        print(f'largest safe quantization_scale for all columns: {max_scales.min()}')
        sys.exit(1)

def parse_args():
    parser = argparse.ArgumentParser(prog='tstokenizers check-params')
    parser.add_argument(
        '--quantiles-path',
        type=str,
        required=True,
        help='CSV of column quantiles from compute-quantiles',
    )
    parser.add_argument(
        '--patch-len',
        type=int,
        required=True,
        help='Number of observations in each patch',
    )
    parser.add_argument(
        '--quantization-scale',
        type=float,
        required=True,
        help='Scale applied to the transform coefficients before rounding',
    )
    return parser.parse_args()

def main():
    args = parse_args()
    check_params(args.quantiles_path, args.patch_len, args.quantization_scale)

if __name__ == '__main__':
    main()
