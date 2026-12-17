'''
export HF_HOME=

python -m tstokenizers.create_examples \
  --input-path=path \
  --output-path=path \
  --num-patches=number
'''

from datasets import Dataset, DatasetDict, load_from_disk
import argparse
import json

def create_examples(input_path, output_path, num_patches):
    dataset = load_from_disk(input_path)
    with open(f'{input_path}/metadata.json') as f:
        config = json.load(f)
    timestamps, texts = dataset['timestamp'][:], dataset['patch_text'][:]
    spacing = config['patch_len'] * config['patch_spacing']
    def generate_examples():
        for start in range(len(texts) - (num_patches - 1) * spacing):
            example_text = ''.join(texts[start:start + num_patches * spacing:spacing])
            yield {'timestamp': timestamps[start], 'example_text': example_text}

    examples = Dataset.from_generator(generate_examples)
    DatasetDict({'train': examples}).save_to_disk(output_path)

    config = {'num_patches': num_patches, **config}
    with open(f'{output_path}/metadata.json', 'w') as f:
        json.dump(config, f, indent=2)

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
    return parser.parse_args()

def main():
    args = parse_args()
    create_examples(args.input_path, args.output_path, args.num_patches)

if __name__ == '__main__':
    main()
