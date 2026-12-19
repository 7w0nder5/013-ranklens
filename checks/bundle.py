"""Create a deterministic Python zip application and standalone sample report."""

import argparse
import hashlib
import zipfile
from pathlib import Path

from ranklens import compare, read_study
from ranklens.output import html, publish

ROOT = Path(__file__).resolve().parents[1]


def build(folder):
    folder.mkdir(parents=True, exist_ok=True)
    app = folder / "ranklens.pyz"
    package = ROOT / "ranklens"
    files = [*package.glob("*.py"), package / "dashboard.html", ROOT / "LICENSE"]
    with zipfile.ZipFile(app, "x") as z:
        z.writestr(
            zipfile.ZipInfo("__main__.py"),
            "from ranklens.__main__ import main\nraise SystemExit(main())\n",
        )
        for file in sorted(files):
            name = file.relative_to(ROOT).as_posix()
            z.writestr(zipfile.ZipInfo(name), file.read_text(encoding="utf-8").encode("utf-8"))
    demo = folder / "demo.html"
    publish(demo, html(compare(read_study(ROOT / "examples" / "demo.json"), "keyword", "hybrid")))
    for path in (app, demo):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
