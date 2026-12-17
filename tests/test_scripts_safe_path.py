"""Scripts that import a sibling module from scripts/ put their own directory on sys.path, because the campaign
runner starts them with `python -P` (no script directory on sys.path; window-12 warm, 2026-12-16: k24v3_sim's
`from k24v3_acc import ...` failed there). Static check: no import, no Neuron SDK."""
import ast
import os

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
SELF_DIR = "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))"


def test_sibling_imports_put_the_script_dir_on_sys_path():
    mods = {f[:-3] for f in os.listdir(SCRIPTS) if f.endswith(".py")}
    bad = []
    for f in sorted(os.listdir(SCRIPTS)):
        if not f.endswith(".py"):
            continue
        src = open(os.path.join(SCRIPTS, f)).read()
        sib = set()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.ImportFrom) and node.module in mods and node.level == 0:
                sib.add(node.module)
            elif isinstance(node, ast.Import):
                sib |= {a.name for a in node.names if a.name in mods}
        if sib - {f[:-3]} and SELF_DIR not in src:
            bad.append(f"{f}: imports {sorted(sib)} without {SELF_DIR}")
    assert not bad, "\n".join(bad)
