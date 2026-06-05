from typing import List, Dict, Optional


class CharTokenizer:
    def __init__(
        self,
        texts: Optional[List[str]] = None,
        special_tokens: Optional[List[str]] = None,
    ):
        if special_tokens is None:
            special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]

        self.special_tokens = special_tokens
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

        if texts is not None:
            self.build_vocab(texts)

    def build_vocab(self, texts: List[str]):
        chars = set()
        for text in texts:
            chars.update(list(text))

        vocab = self.special_tokens + sorted(chars)

        self.token_to_id = {token: idx for idx, token in enumerate(vocab)}
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}
