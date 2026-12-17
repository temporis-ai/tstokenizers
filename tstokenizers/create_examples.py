'''
export HF_HOME=

python -m tstokenizers.create_examples \
  --input-path=path \
  --output-path=path \
  --num-patches=number \
  --patch-len=number \
  --patch-spacing=number
'''

from datasets import Dataset, load_from_disk
import argparse

def create_examples(input_path, output_path, num_patches, patch_len, patch_spacing):
    dataset = load_from_disk(input_path)
    timestamps, texts = dataset['timestamp'][:], dataset['patch_text'][:]
    spacing = patch_len * patch_spacing
    def generate_examples():
        for start in range(len(texts) - (num_patches - 1) * spacing):
            example_text = ''.join(texts[start:start + num_patches * spacing:spacing])
            yield {'timestamp': timestamps[start], 'example_text': example_text}

    examples = Dataset.from_generator(generate_examples)
    examples.save_to_disk(output_path)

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
    return parser.parse_args()

def main():
    args = parse_args()
    create_examples(args.input_path, args.output_path, args.num_patches, args.patch_len, args.patch_spacing)

if __name__ == '__main__':
    main()
