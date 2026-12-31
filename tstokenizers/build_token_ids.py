'''
python -m tstokenizers.build_token_ids \
  --dataset-path=path \
  --tokenizer-path=path \
  --output-path=path \
  --num-proc=number
'''

from .processor import Processor
from datasets import load_from_disk
from transformers import AutoTokenizer
import argparse

def build_token_ids(dataset_path, tokenizer_path, output_path, num_proc):
    processor = Processor(AutoTokenizer.from_pretrained(tokenizer_path))
    def process(example):
        example['token_ids'] = processor.encode(example.pop('patch_texts'), example.pop('event_slots', ()))
        return example

    dataset = load_from_disk(dataset_path)
    dataset.map(process, num_proc=num_proc).save_to_disk(output_path)

def parse_args():
    parser = argparse.ArgumentParser(prog='tstokenizers build-token-ids')
    parser.add_argument(
        '--dataset-path',
        type=str,
        required=True,
        help='Input dataset of grouped patch texts',
    )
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
        help='Output directory for the encoded dataset',
    )
    parser.add_argument(
        '--num-proc',
        type=int,
        help='Number of worker processes for dataset mapping',
    )
    return parser.parse_args()

def main():
    args = parse_args()
    build_token_ids(args.dataset_path, args.tokenizer_path, args.output_path, args.num_proc)

if __name__ == '__main__':
    main()
