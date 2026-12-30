from collections.abc import Iterable


def format_list(items: Iterable[object]) -> str:
    return f"[{', '.join(map(str, items))}]"
