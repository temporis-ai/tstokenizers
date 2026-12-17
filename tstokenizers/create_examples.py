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
import numpy as np

def create_examples(input_path, output_path, num_patches):
    dataset = load_from_disk(input_path)
    with open(f'{input_path}/metadata.json') as f:
        config = json.load(f)
    timestamps = np.array(dataset['timestamp'][:])
    texts = np.array(dataset['patch_text'][:], dtype='S')

    kwargs = {'timestamps': timestamps, 'texts': texts, 'window': num_patches, 'spacing': config['patch_len'] * config['patch_spacing']}
    dataset = Dataset.from_generator(generate_examples, gen_kwargs=kwargs)
    DatasetDict({'train': dataset}).save_to_disk(output_path)

    config = {'num_patches': num_patches, **config}
    with open(f'{output_path}/metadata.json', 'w') as f:
        json.dump(config, f, indent=2)

def generate_examples(timestamps, texts, window, spacing):
    for start in range(0, len(texts) - (window - 1) * spacing):
        indices = start + np.arange(window) * spacing
        yield {'timestamp': timestamps[start], 'example_text': texts[indices].tobytes().decode()}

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
