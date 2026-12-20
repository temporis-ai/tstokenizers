'''
python -m tstokenizers.tokenize_patch_texts \
  --tokenizer-path=path \
  --dataset-path=path \
  --output-path=path \
  --num-proc=number
'''

from .processor import Processor
from datasets import load_from_disk
from transformers import AutoTokenizer
import argparse

def tokenize_patch_texts(tokenizer_path, dataset_path, output_path, num_proc):
    processor = Processor(AutoTokenizer.from_pretrained(tokenizer_path))
    def process(example):
        return {'token_ids': processor.encode(example['patch_texts'], example.get('event_positions', ()))}

    dataset = load_from_disk(dataset_path)
    dataset = dataset.map(process, remove_columns='patch_texts', num_proc=num_proc)
    if 'event_positions' in dataset.column_names:
        dataset = dataset.remove_columns('event_positions')
    dataset.save_to_disk(output_path)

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
        '--output-path',
        type=str,
    )
    parser.add_argument(
        '--num-proc',
        type=int,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    tokenize_patch_texts(args.tokenizer_path, args.dataset_path, args.output_path, args.num_proc)

if __name__ == '__main__':
    main()
