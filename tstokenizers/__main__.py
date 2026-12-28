'''
python -m tstokenizers script --flag=value
'''

from importlib import import_module
import argparse
import sys

def parse_args(argv):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    subparsers.add_parser('fill-and-drop').set_defaults(module='tstokenizers.fill_and_drop')
    subparsers.add_parser('compute-log-diff').set_defaults(module='tstokenizers.compute_log_diff')
    subparsers.add_parser('compute-quantiles').set_defaults(module='tstokenizers.compute_quantiles')
    subparsers.add_parser('check-finite', help='experimental').set_defaults(module='tstokenizers.check_finite')
    subparsers.add_parser('check-params', help='experimental').set_defaults(module='tstokenizers.check_params')
    subparsers.add_parser('serialize-patches').set_defaults(module='tstokenizers.serialize_patches')
    subparsers.add_parser('build-patch-texts').set_defaults(module='tstokenizers.build_patch_texts')
    subparsers.add_parser('train-tokenizer').set_defaults(module='tstokenizers.train_tokenizer')
    subparsers.add_parser('slice-tokenizer').set_defaults(module='tstokenizers.slice_tokenizer')
    subparsers.add_parser('eval-tokenizer').set_defaults(module='tstokenizers.eval_tokenizer')
    subparsers.add_parser('build-token-ids').set_defaults(module='tstokenizers.build_token_ids')
    return parser.parse_args(argv[1:])

def main():
    args = parse_args(sys.argv[:2])
    sys.argv = [' '.join(sys.argv[:2]), *sys.argv[2:]]
    import_module(args.module).main()

if __name__ == '__main__':
    main()
