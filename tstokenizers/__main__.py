'''
python -m tstokenizers script \
  --flag=value
'''

from importlib import import_module
import sys

def main():
    script = sys.argv.pop(1)
    import_module(f'tstokenizers.{script}').main()

if __name__ == '__main__':
    main()
