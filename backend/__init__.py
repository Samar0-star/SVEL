# backend package init - minimal and import-safe for tests
# Keep side-effect free and UTF-8 text only.

__all__ = ["models"]


def _try_import_models():
    try:
        from . import models as _models
        return _models
    except Exception:
        return None


models = _try_import_models()
