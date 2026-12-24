import re
import shlex
from pathlib import Path

import pytest

from facadeseg_rt.cli import _parser

ROOT = Path(__file__).parents[1]
DOCUMENTS = [ROOT / "README.md", ROOT / "web" / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def commands() -> list[str]:
    """Every ``facadeseg-rt`` command in a shell block of the documentation."""
    blocks = [b for d in DOCUMENTS for b in re.findall(r"```sh\n(.*?)```", d.read_text("utf-8"), re.DOTALL)]
    lines = "\n".join(blocks).replace("\\\n", " ").splitlines()
    return sorted(
        {line.removeprefix("uv run ") for line in lines if re.match(r"(uv run )?facadeseg-rt ", line)}
    )


@pytest.mark.parametrize("command", commands())
def test_documented_commands_are_accepted(command: str) -> None:
    _parser().parse_args(shlex.split(command)[1:])


def test_links_between_documents_lead_somewhere() -> None:
    for document in DOCUMENTS:
        text = re.sub(r"```.*?```", "", document.read_text("utf-8"), flags=re.DOTALL)
        for target in re.findall(r"""(?:\]\(|src=\"|srcset=\")(?!https?:|#)([^)#"]+)""", text):
            assert (document.parent / target).exists(), f"{document.name} links to {target}"
