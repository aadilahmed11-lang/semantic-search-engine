
from transformers import AutoTokenizer

from semantic_search.config import EMBEDDING_MODEL_NAME


class TextTokenizer:

    def __init__(self, model_name=EMBEDDING_MODEL_NAME):

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

    def tokenize(self, text: str) -> list[str]:

        return self.tokenizer.tokenize(text)

    def encode(self, text: str) -> list[int]:

        return self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

    def decode(self, token_ids: list[int]) -> str:

        return self.tokenizer.decode(token_ids)

    def count_tokens(self, text: str) -> int:

        return len(self.encode(text))
