"""Exception types used by the package."""


class FlashRagError(Exception):
    """Base class for user-facing errors."""


class ConfigError(FlashRagError):
    """The configuration file is missing something or has an invalid value."""


class NotInitialized(FlashRagError):
    """The index has not been built yet."""


class AlreadyInitialized(FlashRagError):
    """The index already exists and the caller asked for a fresh build."""


class StoreError(FlashRagError):
    """The local LanceDB store could not be opened or modified."""


class EmbeddingError(FlashRagError):
    """The remote embedding provider failed or returned unusable data."""


class ImageError(FlashRagError):
    """An image could not be decoded, resized, or encoded for embedding."""
