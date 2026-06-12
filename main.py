import argparse

import maze

GENSTYLES = ["default", "depth_first_search", "random tiles", "random walls"]
PROGRESS = ["path", "bar", "node_count", "pygame"]


def parse_args():
    p = argparse.ArgumentParser(description="Generate and solve a 2D maze.")
    p.add_argument("-s", "--size", type=int, default=10,
                   help="NxN maze size (default 10)")
    p.add_argument("-g", "--genstyle", choices=GENSTYLES,
                   default="depth_first_search",
                   help="maze generation algorithm")
    p.add_argument("-p", "--progress", choices=PROGRESS, default="path",
                   help="solver progress display")
    p.add_argument("-n", "--iterations", type=int, default=1,
                   help="how many mazes to run; 0 = infinite")
    return p.parse_args()


if __name__ == "__main__":
    maze.main(parse_args())
