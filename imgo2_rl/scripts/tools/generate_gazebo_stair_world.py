#!/usr/bin/env python3
"""Generate the five-lane, twelve-riser Gazebo stair world."""

import argparse
import xml.etree.ElementTree as ET

from generate_gazebo_terrain_world import WORLD_DIR, box, model


LANES = (
    (4, (0.28, 0.68, 0.43)),
    (8, (0.28, 0.54, 0.80)),
    (12, (0.86, 0.66, 0.22)),
    (15, (0.84, 0.44, 0.23)),
    (18, (0.72, 0.29, 0.29)),
)
RISERS = 12
TREAD = 0.35
WIDTH = 2.4
FIRST_EDGE = 2.0
PLATFORM_LENGTH = 2.0
LANE_SPACING = 4.0


def world_bytes():
    tree = ET.parse(WORLD_DIR / "stairs_8cm.world")
    world = tree.getroot().find("world")
    for obstacle in world.findall("model"):
        world.remove(obstacle)

    gui = ET.SubElement(world, "gui")
    camera = ET.SubElement(gui, "camera", name="stairs_overview")
    ET.SubElement(camera, "pose").text = "-12 -9 22 0 0.70 0.74"

    # The platform begins at the twelfth riser. The ground is the last
    # descending surface, so each direction has eleven intermediate treads.
    platform_start = FIRST_EDGE + (RISERS - 1) * TREAD
    platform_end = platform_start + PLATFORM_LENGTH
    for lane, (centimeters, color) in enumerate(LANES):
        link = model(world, f"stairs_{centimeters:02d}cm")
        y = lane * LANE_SPACING
        rise = centimeters / 100
        for index in range(1, RISERS):
            height = index * rise
            ascending_x = FIRST_EDGE + (index - 0.5) * TREAD
            descending_x = platform_end + (RISERS - index - 0.5) * TREAD
            size = (TREAD, WIDTH, height)
            box(link, f"up_{index:02d}", size, (ascending_x, y, height / 2), color)
            box(link, f"down_{RISERS - index:02d}", size, (descending_x, y, height / 2), color)
        height = RISERS * rise
        box(link, "platform", (PLATFORM_LENGTH, WIDTH, height),
            ((platform_start + platform_end) / 2, y, height / 2), color)

    ET.indent(tree, space="  ")
    return ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True) + b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the checked-in world matches the generator.")
    args = parser.parse_args()
    path = WORLD_DIR / "stair.world"
    expected = world_bytes()
    if args.check:
        if not path.is_file() or path.read_bytes() != expected:
            parser.exit(1, f"{path} differs from generated content\n")
    else:
        path.write_bytes(expected)
    print(path)


if __name__ == "__main__":
    main()
