"""Error types shared by the package."""


class ConfigError(Exception):
    """Bad config file, bad setting or missing folder."""


class IndexError_(Exception):
    """Index is missing, broken or built with another model."""


class EmbedderUnavailable(Exception):
    """The optional embedding model is not installed or cannot load."""
