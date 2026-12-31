from importlib import import_module
from tstokenizers.__main__ import main
import pytest
import sys

def test_command_required(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['tstokenizers'])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert 'usage: tstokenizers [-h] command' in capsys.readouterr().err

@pytest.mark.parametrize('command, flags', [
    ('compute-log-diff', '--csv-path --output-path --patch-spacing'),
    ('compute-quantiles', '--csv-path --output-path'),
    ('check-finite', '--csv-path'),
    ('check-params', '--quantiles-path --patch-len --quantization-scale'),
    ('serialize-patches', '--csv-path --quantiles-path --output-path --patch-len --patch-spacing --quantization-scale'),
    ('build-patch-texts', '--dataset-path --output-path --num-patches --patch-len --patch-spacing'),
    ('train-tokenizer', '--dataset-path --output-path --vocab-size'),
    ('slice-tokenizer', '--tokenizer-path --output-path --new-vocab-size'),
    ('eval-tokenizer', '--tokenizer-path --dataset-path'),
    ('build-token-ids', '--dataset-path --tokenizer-path --output-path'),
])
def test_required_flags(command, flags, monkeypatch, capsys):
    # Invalid arguments must stop before a script can open files or load a tokenizer.
    name = command.replace('-', '_')
    module = import_module(f'tstokenizers.{name}')
    monkeypatch.setattr(module, name, lambda *args: pytest.fail('script ran with missing arguments'))
    monkeypatch.setattr(sys, 'argv', ['tstokenizers', command])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert f'usage: tstokenizers {command} ' in message
    missing = message.split('error:')[-1]
    for flag in flags.split():
        assert flag in missing
    assert '--num-proc' not in missing
    assert '--add-evt-token' not in missing
