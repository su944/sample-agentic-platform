"""Provider-independent memory errors."""


class SessionRevisionConflict(Exception):
    """The conversation changed after the caller read it."""


class SessionRevisionUnsupported(Exception):
    """The selected provider cannot guarantee conditional history writes."""
