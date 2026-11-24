"""Start a new Wallpaper Engine project from the depthwall template.

    python tools/new_we_project.py "Leda" --from output/FireEmblemFortunesWeave_Leda

Copies  <myprojects>/_depthwall_template  to  <myprojects>/<name>, sets its title,
and drops the depthwall results (canvas, depth map, petal sprites) into an
_import folder inside the new project so they are one click away in the editor's
file dialogs. Swapping them into the layers is still done in the editor, because
Wallpaper Engine converts images into its own .tex format on import.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

DEFAULT_WE = Path(r"C:\Program Files (x86)\Steam\steamapps\common\wallpaper_engine\projects\myprojects")
TEMPLATE = "_depthwall_template"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("title", help="wallpaper title, e.g. \"Leda\"")
    p.add_argument("--from", dest="src", type=Path, help="depthwall output folder for this image, e.g. output/art")
    p.add_argument("--we-dir", type=Path, default=DEFAULT_WE, help=f"Wallpaper Engine myprojects folder (default: {DEFAULT_WE})")
    a = p.parse_args(argv)

    tpl = a.we_dir / TEMPLATE
    if not (tpl / "project.json").exists():
        sys.exit(f"template not found: {tpl}")
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", a.title).strip("_").lower() or "wallpaper"
    dst = a.we_dir / slug
    if dst.exists():
        sys.exit(f"already exists: {dst} (pick another title)")

    shutil.copytree(tpl, dst)
    proj = json.loads((dst / "project.json").read_text(encoding="utf-8"))
    proj["title"] = a.title
    (dst / "project.json").write_text(json.dumps(proj, indent="\t"), encoding="utf-8")

    sprites = []
    if a.src:
        imp = dst / "_import"
        imp.mkdir()
        for name in ("canvas.png", "depth.png"):
            f = a.src / name
            if f.exists():
                shutil.copy2(f, imp / name)
            else:
                print(f"warning: {f} not found")
        sprites = sorted((a.src / "sprites").glob("sprite_*.png")) if (a.src / "sprites").is_dir() else []
        for f in sprites:
            shutil.copy2(f, imp / f.name)

    print(f"Created {dst}")
    print("In Wallpaper Engine, open it and swap in the files from its _import folder:")
    print("  1. Main image layer -> canvas.png   (keep Parallax Depth 0/0)")
    print("  2. Depth Parallax effect -> Depth Map -> depth.png")
    if sprites:
        print(f"  3. Petals layer -> Edit -> Material -> Albedo -> {sprites[0].name}")
    else:
        print("  3. No sprites for this image: hide or delete the Petals layer")
    print("  4. Replace the preview thumbnail when you're happy with it")


if __name__ == "__main__":
    main()
