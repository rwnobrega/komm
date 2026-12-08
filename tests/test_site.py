from pathlib import Path

import pytest

MAX_WIDTH = 80
DOCS = Path(__file__).parents[1] / "site" / "docs"


def long_code_lines(path):
    in_code = False
    for i, line in enumerate(path.read_text().splitlines()):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif in_code and len(line) > MAX_WIDTH:
            yield i + 1


@pytest.mark.parametrize(
    "path",
    sorted(DOCS.rglob("*.md")),
    ids=lambda path: path.relative_to(DOCS).as_posix(),
)
def test_code_width(path):
    assert list(long_code_lines(path)) == []
