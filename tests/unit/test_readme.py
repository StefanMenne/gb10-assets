"""README.md lists every command, MCP tool, skill and bundled Blender script (the overview tables stay complete)."""
import re

from gb10_assets.server.config import REPO_ROOT
from gb10_assets.shared.schemas import BLENDER_SCRIPTS

README = (REPO_ROOT / "README.md").read_text()
SECTION = README.split("## Commands and skills", 1)[1].split("\n## ", 1)[0]


def listed(name):
    return f"`{name}`" in SECTION


def test_cli_commands():
    src = (REPO_ROOT / "src" / "gb10_assets" / "cli.py").read_text()
    commands = set(re.findall(r'add_parser\("([a-z0-9-]+)"', src)) | set(re.findall(r'a\.cmd == "([a-z0-9-]+)"', src))
    missing = sorted(c for c in commands if not listed(c) and f"gb10-assets {c}`" not in SECTION)
    assert not missing


def test_mcp_tools():
    src = (REPO_ROOT / "src" / "gb10_assets" / "client" / "mcp_server.py").read_text()
    tools = re.findall(r"@tool\([^)]*\)\s*\n\s*def ([a-z_0-9]+)\(", src)
    assert len(tools) > 10
    assert not [t for t in tools if not listed(t)]


def test_skills():
    skills = [p.parent.name for p in (REPO_ROOT / "plugin" / "skills").glob("*/SKILL.md")]
    assert not [s for s in skills if not listed(s)]


def test_blender_scripts():
    assert not [s for s in BLENDER_SCRIPTS if not listed(s)]
