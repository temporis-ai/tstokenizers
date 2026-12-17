'''
export HF_HOME=

python -m tstokenizers.create_examples \
  --input-path=path \
  --output-path=path \
  --num-patches=number
'''

from datasets import Dataset, DatasetDict
import argparse
import json
import numpy as np
import pyarrow.parquet as pq

def create_examples(input_path, output_path, num_patches):
    table = pq.read_table(input_path)
    metadata = {key.decode(): value.decode() for key, value in table.schema.metadata.items()}
    patch_len, patch_spacing = int(metadata['patch_len']), int(metadata['patch_spacing'])
    timestamps = table['timestamp'].to_numpy()
    texts = table['patch_text'].combine_chunks()
    values = np.frombuffer(texts.buffers()[2], dtype=np.uint8).reshape(len(texts), -1)

    kwargs = {'timestamps': timestamps, 'values': values, 'window': num_patches, 'spacing': patch_len * patch_spacing}
    dataset = Dataset.from_generator(generate_examples, gen_kwargs=kwargs)
    DatasetDict({'train': dataset}).save_to_disk(output_path)

    config = {
        'num_patches': num_patches,
        'patch_len': patch_len,
        'patch_spacing': patch_spacing,
        'quantization_scale': float(metadata['quantization_scale']),
    }
    with open(f'{output_path}/metadata.json', 'w') as f:
        json.dump(config, f, indent=2)

def generate_examples(timestamps, values, window, spacing):
    for start in range(0, len(values) - (window - 1) * spacing):
        indices = start + np.arange(window) * spacing
        yield {'timestamp': timestamps[start], 'example_text': values[indices].tobytes().decode()}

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
