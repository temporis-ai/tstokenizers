# tstokenizers

Time series tokenizer for autoregressive modeling. Converts multivariate time
series into text, then trains a BPE tokenizer on it. Based on the FAST method
by Physical Intelligence.

## Installation

```bash
pip install tstokenizers
```

## Usage

Serialize a DataFrame into text. Its row count must be a multiple of
`patch_len`.

```python
from tstokenizers import Serializer
import numpy as np
import pandas as pd

df = pd.DataFrame({
    'sin': np.sin(np.linspace(0, 10, 128)),
    'cos': np.cos(np.linspace(0, 10, 128)),
})
quantiles = df.quantile([0.01, 0.99])

serializer = Serializer(quantiles, patch_len=8, quantization_scale=100)
text = serializer.encode(df)
df_decoded = serializer.decode(text)
patch_text_len = serializer.patch_text_len()
```

Train a BPE tokenizer on a Hugging Face dataset with a `patch_text` column, where each entry is the text of one patch:

```bash
tstokenizers train-tokenizer --dataset-path=path --output-path=path --vocab-size=1024
```

Encode text into token ids:

```python
from transformers import AutoTokenizer
from tstokenizers import Processor

processor = Processor(AutoTokenizer.from_pretrained(path))
token_ids = processor.encode(text, patch_text_len)
```

## Citation

This package applies the FAST approach to time series:

Pertsch et al., "FAST: Efficient Action Tokenization for Vision-Language-Action Models", 2025.
https://arxiv.org/abs/2501.09747

## License

Apache 2.0

## Check a CSV before computing quantiles

From a source checkout, check the raw values or the output of
`compute_log_diff` before using that same file for quantiles or serialization:

```bash
python tools/check_csv.py series.csv
```

For example, `timestamp,price` followed by `2026-01-01,12.5` passes (exit 0).
Replacing the price with `inf` stops the check at line 2, column price (exit 1).
The check reads one row at a time, rejects empty cells and nonfinite or
nonnumeric observations, and leaves the input alone. Timestamps must be
present but their format and order are not checked.
