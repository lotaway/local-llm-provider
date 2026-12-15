class SessionNotFound(LookupError):
    pass


class SessionStateConflict(ValueError):
    pass
