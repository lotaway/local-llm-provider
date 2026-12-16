from typing import Any


class ModelTokenCounter:
    def __init__(self, model: Any):
        self._model = model

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        tokenizer = self._tokenizer()
        normalized = self._normalize_messages(messages)
        if hasattr(tokenizer, "apply_chat_template"):
            tokens = tokenizer.apply_chat_template(
                normalized, tokenize=True, add_generation_prompt=False
            )
            return len(tokens)
        serialized = "\n".join(
            f"{message['role']}: {message['content']}" for message in normalized
        )
        return len(tokenizer.encode(serialized, add_special_tokens=False))

    def count_text(self, value: str) -> int:
        tokenizer = self._tokenizer()
        return len(tokenizer.encode(value, add_special_tokens=False))

    def truncate_message(self, message: dict[str, Any], max_tokens: int):
        tokenizer = self._tokenizer()
        if max_tokens < 1 or not callable(getattr(tokenizer, "decode", None)):
            return None
        token_ids = tokenizer.encode(message["content"], add_special_tokens=False)
        return self._largest_prefix(tokenizer, message, token_ids, max_tokens)

    def _largest_prefix(self, tokenizer, message, token_ids, max_tokens):
        low, high, best = 1, len(token_ids), None
        while low <= high:
            middle = (low + high) // 2
            candidate = self._message_prefix(tokenizer, message, token_ids, middle)
            if self.count_messages([candidate]) <= max_tokens:
                best = candidate
                low = middle + 1
            else:
                high = middle - 1
        return self._mark_truncated(best, max_tokens)

    @staticmethod
    def _message_prefix(tokenizer, message, token_ids, length):
        content = tokenizer.decode(token_ids[:length], skip_special_tokens=True)
        return {**message, "content": content}

    def _mark_truncated(self, message, max_tokens):
        if message is None:
            return None
        marked = {**message, "content": message["content"] + "\n[truncated]", "content_truncated": True}
        return marked if self.count_messages([marked]) <= max_tokens else {
            **message, "content_truncated": True
        }

    def context_window(self) -> int:
        tokenizer = self._tokenizer()
        length = getattr(tokenizer, "model_max_length", None)
        if isinstance(length, int) and 1 < length < 1_000_000:
            return length
        engine_length = getattr(self._model.engine, "n_ctx", None)
        if isinstance(engine_length, int) and engine_length > 1:
            return engine_length
        engine_length = getattr(self._model.engine, "max_model_len", None)
        if isinstance(engine_length, int) and engine_length > 1:
            return engine_length
        raise RuntimeError("Model context window is unavailable")

    def _tokenizer(self):
        self._model.load_model()
        tokenizer = getattr(self._model.engine, "tokenizer", None)
        if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
            raise RuntimeError("The active model does not expose a tokenizer")
        return tokenizer

    @staticmethod
    def _normalize_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
        return [
            {"role": message["role"], "content": message["content"]}
            for message in messages
        ]
