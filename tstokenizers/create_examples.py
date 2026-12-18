'''
python -m tstokenizers.create_examples \
  --input-path=path \
  --output-path=path \
  --num-patches=number \
  --patch-len=number \
  --patch-spacing=number \
  --num-proc=number
'''

from datasets import load_from_disk
import argparse

def create_examples(input_path, output_path, num_patches, patch_len, patch_spacing, num_proc):
    count, step = num_patches, patch_len * patch_spacing
    dataset = load_from_disk(input_path)
    def process(example, index):
        texts = dataset[index:index + count * step:step]['patch_text']
        example['example_text'] = ''.join(texts)
        return example

    timestamps = dataset.select_columns('timestamp').take(len(dataset) - (count - 1) * step)
    timestamps.map(process, with_indices=True, num_proc=num_proc).save_to_disk(output_path)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input-path',
        type=str,
    )
    parser.add_argument(
        '--output-path',
        type=str,
    )
    parser.add_argument(
        '--num-patches',
        type=int,
    )
    parser.add_argument(
        '--patch-len',
        type=int,
    )
    parser.add_argument(
        '--patch-spacing',
        type=int,
    )
    parser.add_argument(
        '--num-proc',
        type=int,
    )
    return parser.parse_args()

def main():
    args = parse_args()
    create_examples(args.input_path, args.output_path, args.num_patches, args.patch_len, args.patch_spacing, args.num_proc)

if __name__ == '__main__':
    main()
