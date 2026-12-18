'''
python -m tstokenizers script --flag=value
'''

from importlib import import_module
import argparse
import sys

def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        'script',
        choices=['compute_log_diff', 'compute_quantiles', 'train_tokenizer', 'slice_tokenizer', 'eval_tokenizer'],
    )
    return parser.parse_known_args()

def main():
    args, flags = parse_args()
    sys.argv[1:] = flags
    import_module(f'tstokenizers.{args.script}').main()

if __name__ == '__main__':
    main()
