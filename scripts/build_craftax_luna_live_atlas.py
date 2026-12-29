"""Use installed Craftax sprites to draw the controller's recorded symbolic view."""

import argparse
import json
import os
from hashlib import sha256
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from scripts.craftax_luna_live_view import SITE, write_atomic

TERRAIN = {
    ",": "gravel", "#": "wall", "~": "water", "f": "fountain", "L": "lava", "s": "stone",
    "c": "coal", "i": "iron", "d": "diamond", "T": "table", "F": "furnace", "P": "plant",
    "p": "plant-ripe", "$": "chest", "E": "enchantment_table_fire", "e": "enchantment_table_ice",
    "z": "sapphire", "r": "ruby", "B": "necromancer", "b": "necromancer_vulnerable",
}
THEMES = (
    {".": "grass", ",": "sand", "t": "tree"},
    {".": "path", "t": "stalagmite"},
    {".": "path", "t": "stalagmite"},
    {".": "path_moss", "#": "wall_moss", "t": "stalagmite"},
    {".": "path", "t": "stalagmite"},
    {".": "path", "t": "stalagmite"},
    {".": "fire_grass", "t": "fire_tree", "s": "fire_stone"},
    {".": "ice_grass", "t": "ice_shrub"},
    {".": "path", "t": "grave"},
)
CREATURES = (
    "zombie", "gnome warrior", "orc soldier", "lizard", "knight", "troll", "pigman", "frost troll",
    "cow", "bat", "snail", "skeleton", "gnome archer", "orc mage", "kobold", "deep thing",
    "fire elemental", "ice elemental",
)
ITEMS = {">": "ladder_down", "<": "ladder_up", "v": "ladder_down_blocked", "*": "torch_on_path"}


def build(site):
    assets = Path(find_spec("craftax").origin).parent / "assets"
    target = site / "craftax-live"
    copied = {}

    def sprite(name):
        basename = f"{name}.png"
        path = f"sprites/{basename}"
        if basename not in copied:
            data = (assets / basename).read_bytes()
            write_atomic(target / path, data)
            copied[basename] = sha256(data).hexdigest()
        return path

    terrain = {str(floor): {key: sprite(name) for key, name in (TERRAIN | theme).items()}
               for floor, theme in enumerate(THEMES)}
    creatures = dict(zip(CREATURES, (name.replace(" ", "_") for name in CREATURES), strict=True))
    creatures |= {"archer": "knight_archer", "enemy_projectile": "arrow-right", "own_projectile": "arrow-right"}
    atlas = {"craftax_version": version("craftax"), "terrain": terrain,
             "items": {key: sprite(name) for key, name in ITEMS.items()},
             "entities": {name: sprite(file) for name, file in creatures.items()},
             "player": {direction[0].upper(): sprite(f"player-{direction}") for direction in ("up", "right", "down", "left")},
             "assets_sha256": copied}
    write_atomic(target / "sprite-atlas.json", (json.dumps(atlas, indent=2, sort_keys=True) + "\n").encode())
    return len(copied)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=SITE)
    args = parser.parse_args()
    if os.environ.get("CARL_CAMPAIGN_MAX_USD") != "0":
        parser.error("Build the sprite atlas from local files with zero model budget")
    print(json.dumps({"sprites": build(args.site), "new_model_requests": 0}))


if __name__ == "__main__":
    main()
