'''
python -m tstokenizers script --flag=value
'''

from importlib import import_module
import argparse
import sys

def parse_args(argv):
    parser = argparse.ArgumentParser(prog='tstokenizers')
    subparsers = parser.add_subparsers(required=True, metavar='command')
    commands = {
        'compute-log-diff': 'Compute log differences between spaced observations',
        'compute-quantiles': 'Compute column quantiles from a time series CSV',
        'check-finite': 'Check a time series CSV for missing or nonfinite values (experimental)',
        'check-params': 'Check patch and quantization settings against column quantiles (experimental)',
        'serialize-patches': 'Convert a time series CSV into a dataset of patch texts',
        'build-patch-texts': 'Group consecutive patches into examples',
        'train-tokenizer': 'Train a BPE tokenizer on patch texts',
        'slice-tokenizer': 'Reduce the vocabulary of a trained tokenizer',
        'eval-tokenizer': 'Measure the number of tokens per character in patch texts',
        'build-token-ids': 'Encode groups of patch texts into token IDs',
    }
    for command, help_text in commands.items():
        module = command.replace('-', '_')
        subparsers.add_parser(command, help=help_text).set_defaults(module=f'tstokenizers.{module}')
    return parser.parse_args(argv[1:])

def main():
    args = parse_args(sys.argv[:2])
    sys.argv = [' '.join(sys.argv[:2]), *sys.argv[2:]]
    import_module(args.module).main()

if __name__ == '__main__':
    main()
