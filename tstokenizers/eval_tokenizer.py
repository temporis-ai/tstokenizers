'''
python -m tstokenizers.eval_tokenizer \
  --tokenizer-path=path \
  --dataset-path=path \
  --num-proc=number
'''

from datasets import load_from_disk
from transformers import AutoTokenizer
from tstokenizers import Processor
import argparse

def eval_tokenizer(tokenizer_path, dataset_path, num_proc):
    processor = Processor(AutoTokenizer.from_pretrained(tokenizer_path))
    def add_lengths(example):
        text = example['text']
        token_ids = processor.encode(text, len(text))
        example['num_chars'] = len(text)
        example['num_tokens'] = len(token_ids) - 1 # Exclude BOS token
        return example

    dataset = load_from_disk(dataset_path)
    dataset = dataset.map(add_lengths, remove_columns=dataset.column_names, num_proc=num_proc)
    return sum(dataset['num_tokens']) / sum(dataset['num_chars'])

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--tokenizer-path',
        type=str,
    )
    parser.add_argument(
        '--dataset-path',
        type=str,
    )
    parser.add_argument(
        '--num-proc',
        type=int,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    tokens_per_char = eval_tokenizer(args.tokenizer_path, args.dataset_path, args.num_proc)
    print(f'{tokens_per_char=}')

if __name__ == '__main__':
    main()
