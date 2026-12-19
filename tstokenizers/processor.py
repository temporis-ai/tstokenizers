class Processor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.vocab = tokenizer.get_vocab()
        self.bos_token_id = tokenizer.bos_token_id
        self.evt_token_id = tokenizer.convert_tokens_to_ids('«EVT»')

    def encode(self, patch_texts, event_positions=()):
        if not all(c in self.vocab for c in ''.join(patch_texts)):
            raise ValueError("Patch texts have characters outside the tokenizer's vocabulary")
        input_ids = [[self.bos_token_id]] + self.tokenizer(patch_texts)['input_ids']
        event_ids = [[self.evt_token_id] * event_positions.count(i) for i in range(len(input_ids))]
        token_ids = []
        for x, y in zip(input_ids, event_ids):
            token_ids += x + y
        return token_ids
