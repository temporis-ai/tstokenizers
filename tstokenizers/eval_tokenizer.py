'''
python -m tstokenizers.eval_tokenizer \
  --tokenizer-path=path \
  --dataset-path=path \
  --num-proc=number
'''

from datasets import load_from_disk
from transformers import AutoTokenizer
import argparse

def eval_tokenizer(tokenizer_path, dataset_path, num_proc):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    def count(example):
        num_chars = len(example['patch_text'])
        num_tokens = len(tokenizer(example['patch_text'])['input_ids'])
        return {'num_chars': num_chars, 'num_tokens': num_tokens}

    dataset = load_from_disk(dataset_path)
    dataset = dataset.map(count, remove_columns=dataset.column_names, num_proc=num_proc)
    return sum(dataset['num_tokens']) / sum(dataset['num_chars'])

def parse_args():
    parser = argparse.ArgumentParser(prog='tstokenizers eval-tokenizer')
    parser.add_argument(
        '--tokenizer-path',
        type=str,
        required=True,
        help='Trained tokenizer directory or model ID',
    )
    parser.add_argument(
        '--dataset-path',
        type=str,
        required=True,
        help='Input dataset of patch texts',
    )
    parser.add_argument(
        '--num-proc',
        type=int,
        help='Number of worker processes for dataset mapping',
    )
    return parser.parse_args()

def main():
    args = parse_args()
    tokens_per_char = eval_tokenizer(args.tokenizer_path, args.dataset_path, args.num_proc)
    print(f'{tokens_per_char=}')

if __name__ == '__main__':
    main()
