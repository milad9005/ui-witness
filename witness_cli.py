"""The console commands of the witness (pyproject.toml's [project.scripts]).

  witness <agent-device arguments>   bin/witness.py: passes the command to AGENT_DEVICE_REAL and records a tape of a UI action
  witness-tape <run dir>             tape.py: writes <run dir>/tape.txt from the ledger recorded there

v0.1 runs from its own tree (pip install -e <tree>): the scripts find their files next to themselves.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _run(relative):
    script = HERE / relative
    if not script.is_file():
        sys.exit(f"witness: {relative} is not next to {Path(__file__).name}; install the witness from its tree "
                 "(pip install -e <tree>)")
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")


def main():
    _run("bin/witness.py")


def tape():
    _run("tape.py")


if __name__ == "__main__":
    main()
