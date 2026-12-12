class CallableToolRegistry(dict):
    def register(self, name, definition):
        if not name or not isinstance(definition, dict) or not callable(definition.get("callable")):
            raise ValueError("tool registration requires a name and callable")
        self[name] = dict(definition)
        return self[name]

    def get_callable(self, name):
        definition = self.get(name)
        return definition.get("callable") if definition else None
