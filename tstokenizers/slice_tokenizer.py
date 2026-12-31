'''
python -m tstokenizers.slice_tokenizer \
  --tokenizer-path=path \
  --output-path=path \
  --new-vocab-size=number
'''

from tokenizers import models
from transformers import AutoTokenizer
import argparse
import json

def slice_tokenizer(tokenizer_path, output_path, new_vocab_size):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model_state = json.loads(tokenizer.backend_tokenizer.model.__getstate__())
    min_vocab_size, old_vocab_size = len(model_state['vocab']) - len(model_state['merges']), len(model_state['vocab'])
    if not min_vocab_size <= new_vocab_size < old_vocab_size:
        raise ValueError(f'New vocab size must be at least {min_vocab_size} and less than {old_vocab_size}')
    new_vocab = {k: v for k, v in model_state['vocab'].items() if v < new_vocab_size}
    new_merges = [tuple(item) for item in model_state['merges'][:new_vocab_size-old_vocab_size]]
    tokenizer.backend_tokenizer.model = models.BPE(new_vocab, new_merges)
    tokenizer.save_pretrained(output_path)
    AutoTokenizer.from_pretrained(output_path).save_pretrained(output_path)

def parse_args():
    parser = argparse.ArgumentParser(prog='tstokenizers slice-tokenizer')
    parser.add_argument(
        '--tokenizer-path',
        type=str,
        required=True,
        help='Trained tokenizer directory or model ID',
    )
    parser.add_argument(
        '--output-path',
        type=str,
        required=True,
        help='Output directory for the smaller tokenizer',
    )
    parser.add_argument(
        '--new-vocab-size',
        type=int,
        required=True,
        help='Number of vocabulary entries to retain',
    )
    return parser.parse_args()

def main():
    args = parse_args()
    slice_tokenizer(args.tokenizer_path, args.output_path, args.new_vocab_size)

if __name__ == '__main__':
    main()
