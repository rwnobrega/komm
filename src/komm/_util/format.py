from typing import Any, cast


def format_list_no_quotes(a: Any | list[Any]) -> str:
    if isinstance(a, list):
        items = cast(list[Any], a)
        return "[" + ", ".join(format_list_no_quotes(x) for x in items) + "]"
    return str(a)
