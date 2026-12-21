# tstokenizers

Time series tokenizer for autoregressive modeling. Converts multivariate time
series into text, then trains a BPE tokenizer on it. Based on the FAST method
by Physical Intelligence.

## Installation

```bash
pip install tstokenizers
```

## Usage

The four steps below run top to bottom with nothing but the package installed.

Serialize a DataFrame into text. Every `patch_len` rows form one patch, and
each patch becomes a piece of text of the same length, so the row count must
be a multiple of `patch_len`. The quantiles put each column on a common scale,
and `quantization_scale` sets how finely values are rounded: higher keeps more
detail. `decode` turns the text back into a DataFrame close to the original.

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
```

Cut the text into patch texts, one per patch, and save them as a dataset with
a `patch_text` column. This is what the tokenizer is trained on.

```python
from datasets import Dataset

patch_text_len = serializer.patch_text_len()
patch_texts = [text[i:i + patch_text_len] for i in range(0, len(text), patch_text_len)]
Dataset.from_dict({'patch_text': patch_texts}).save_to_disk('patches')
```

Train a BPE tokenizer on that dataset. It learns which pieces of patch text
come up often and gives each one a token. `--vocab-size` is the largest the
vocabulary may grow; this tiny example stops well short of it.

```bash
tstokenizers train-tokenizer --dataset-path=patches --output-path=tokenizer --vocab-size=1024
```

Encode the patch texts into token ids. The result is one list of numbers for a
model to read: a start token, then the tokens of each patch in order.

```python
from transformers import AutoTokenizer
from tstokenizers import Processor

processor = Processor(AutoTokenizer.from_pretrained('tokenizer'))
token_ids = processor.encode(patch_texts)
```

## Citation

This package applies the FAST approach to time series:

Pertsch et al., "FAST: Efficient Action Tokenization for Vision-Language-Action Models", 2025.
https://arxiv.org/abs/2501.09747

## License

Apache 2.0
