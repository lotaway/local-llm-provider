from collections.abc import Mapping


class LLMModelRouter:
    def __init__(self, models: Mapping[str, object], default_model_id: str):
        self._models = dict(models)
        if not self._models or default_model_id not in self._models:
            raise ValueError("default model must be registered")
        if any(not isinstance(key, str) or not key.strip() for key in self._models):
            raise ValueError("model IDs must be non-empty strings")
        self.default_model_id = default_model_id

    @property
    def allowed_model_ids(self):
        return tuple(sorted(self._models))

    def resolve(self, model_id: str | None = None):
        selected = model_id or self.default_model_id
        if selected not in self._models:
            raise ValueError("model is not in the server allowlist")
        return self._models[selected]

    def resolve_id(self, model_id: str | None = None):
        selected = model_id or self.default_model_id
        self.resolve(selected)
        return selected
