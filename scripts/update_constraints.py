"""
scripts/update_constraints.py
Rewrite constraints.txt: the exact version of every package the app installs.

requirements.txt lists what the app needs as version ranges and applies constraints.txt with a `-c` line, so
`pip install -r requirements.txt` (the Render build command) installs exactly the versions written here.
Without it every deploy picks up whatever was released that day, and a new release of any package can stop
a deploy from starting (opentelemetry-api 1.46.0 did, on 4 December 2026).

Run this when you want newer packages, then run the tests against the result before committing:

    python scripts/update_constraints.py

It builds a throwaway environment, installs requirements.txt there without the old constraints, and writes
down what pip chose. Render runs Linux, so packages that only Linux installs (uvloop) are looked up as well
and written down with the version a Linux install would get. Run it with the Python version Render uses.
Standard library only; needs network access to PyPI and takes a few minutes.
"""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = ROOT / "requirements.txt"
CONSTRAINTS = ROOT / "constraints.txt"

# Runs inside the throwaway environment (it borrows pip's own copy of `packaging`). Walks the dependencies
# the way a Linux install would and prints `name==version` for each package that is not installed here.
# A package missing here is read from its Linux wheel, so its own dependencies are followed too.
LINUX_ONLY = '''
import importlib.metadata as md, pathlib, re, subprocess, sys, tempfile, zipfile
from email.parser import Parser
from pip._vendor.packaging.markers import default_environment
from pip._vendor.packaging.requirements import Requirement

def canon(name):
    return re.sub("[-_.]+", "-", name).lower()

installed = {canon(d.metadata["Name"]): d for d in md.distributions()}
linux = dict(default_environment(), sys_platform="linux", platform_system="Linux", os_name="posix",
             platform_machine="x86_64")
python = "%d.%d" % sys.version_info[:2]
found = {}  # package that only Linux installs -> (version, its requirement lines)

def linux_wheel(req):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", "--quiet", "--no-deps", "--only-binary=:all:",
                        "--implementation", "cp", "--python-version", python,
                        "--platform", "manylinux_2_28_x86_64", "--platform", "manylinux_2_17_x86_64",
                        "--platform", "manylinux2014_x86_64", "--dest", tmp,
                        req.name + str(req.specifier)], check=True)
        wheel = next(pathlib.Path(tmp).glob("*.whl"))
        with zipfile.ZipFile(wheel) as z:
            meta = Parser().parsestr(z.read(next(n for n in z.namelist()
                                                 if n.endswith(".dist-info/METADATA"))).decode("utf-8"))
    return meta["Version"], meta.get_all("Requires-Dist") or []

def requires(req):
    name = canon(req.name)
    if name in installed:
        return installed[name].requires or []
    if name not in found:
        found[name] = linux_wheel(req)
    return found[name][1]

lines = [ln.split(" #")[0].strip() for ln in open(sys.argv[1], encoding="utf-8")]
todo = [Requirement(ln) for ln in lines if ln and not ln.startswith(("#", "-"))]
seen = {}  # package -> extras already walked
while todo:
    req = todo.pop()
    name = canon(req.name)
    new = ({""} | set(req.extras)) - seen.setdefault(name, set())
    seen[name] |= new
    for extra in new:
        for line in requires(req):
            dep = Requirement(line)
            if (extra == "" if dep.marker is None else dep.marker.evaluate(dict(linux, extra=extra))):
                todo.append(dep)
for name in sorted(found):
    print(name + "==" + found[name][0])
'''


def main() -> None:
    ranges = [ln for ln in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
              if not ln.strip().startswith(("-c ", "--constraint"))]
    with tempfile.TemporaryDirectory() as tmp:
        env = Path(tmp) / "env"
        venv.create(env, with_pip=True)
        py = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        unpinned = Path(tmp) / "requirements.txt"
        unpinned.write_text("\n".join(ranges) + "\n", encoding="utf-8")
        helper = Path(tmp) / "linux_only.py"
        helper.write_text(LINUX_ONLY, encoding="utf-8")
        subprocess.run([str(py), "-m", "pip", "install", "--quiet", "--upgrade", "pip"], check=True)
        subprocess.run([str(py), "-m", "pip", "install", "--quiet", "-r", str(unpinned)], check=True)
        subprocess.run([str(py), "-m", "pip", "check"], check=True)
        frozen = subprocess.run([str(py), "-m", "pip", "freeze", "--all"], check=True, capture_output=True,
                                text=True).stdout.splitlines()
        linux_only = [] if sys.platform == "linux" else subprocess.run(
            [str(py), str(helper), str(unpinned)], check=True, capture_output=True, text=True).stdout.split()
    pins = sorted((ln for ln in frozen + linux_only
                   if "==" in ln and not ln.lower().startswith(("pip==", "setuptools==", "wheel=="))),
                  key=str.lower)
    header = [
        "# Exact versions of every package the app installs. Written by scripts/update_constraints.py; do not edit",
        "# by hand. requirements.txt applies this file, so a deploy installs these versions and nothing newer.",
        f"# Resolved on {dt.date.today().isoformat()} with Python {sys.version_info.major}.{sys.version_info.minor} "
        f"on {sys.platform}." + (f" Added for Linux, where the app is deployed: {', '.join(linux_only)}."
                                 if linux_only else ""),
    ]
    CONSTRAINTS.write_text("\n".join(header + pins) + "\n", encoding="utf-8", newline="\n")
    print(f"{CONSTRAINTS.name}: {len(pins)} packages" + (f" ({len(linux_only)} for Linux only)" if linux_only else ""))


if __name__ == "__main__":
    main()
