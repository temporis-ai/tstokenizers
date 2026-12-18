'''
python -m tstokenizers train_tokenizer \
  --dataset-path=path \
  --output-path=path \
  --vocab-size=size
'''

from importlib import import_module
import sys

def main():
    name = sys.argv.pop(1)
    import_module(f'tstokenizers.{name}').main()

if __name__ == '__main__':
    main()
