from typing import Any


def mkdocstrings(**options: Any):
    def decorator[T](cls: type[T]) -> type[T]:
        def _doc_options(cls: type[T]) -> dict[str, Any]:
            return options

        setattr(cls, "_doc_options", classmethod(_doc_options))
        return cls

    return decorator
