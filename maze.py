import copy
from dataclasses import dataclass
import math
from multiprocessing import Process
from multiprocessing.managers import SharedMemoryManager
import numpy as np
import random
import sys
import threading
from typing import *
import time


class DisplayClosed(Exception):
    """Raised when the pygame display window is closed by the user."""


_display_closed = threading.Event()


def _watch_display_close(state):
    """Poll the shared display_state flag; set the event when cleared."""
    while state[0]:
        time.sleep(0.05)
    _display_closed.set()


def _raise_if_closed():
    if _display_closed.is_set():
        raise DisplayClosed


def _sleep(secs):
    """Sleep that raises DisplayClosed if the window closes mid-sleep."""
    if _display_closed.wait(secs):
        raise DisplayClosed


# Print iterations progress
def printProgressBar(
    iteration,
    total,
    prefix="",
    suffix="",
    decimals=1,
    length=100,
    fill="█",
    printEnd="\r",
):
    """
    Call in a loop to create terminal progress bar
    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        length      - Optional  : character length of bar (Int)
        fill        - Optional  : bar fill character (Str)
        printEnd    - Optional  : end character (e.g. "\r", "\r\n") (Str)
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + "-" * (length - filledLength)
    print("\r%s |%s| %s%% %s" % (prefix, bar, percent, suffix), end=printEnd)
    # Print New Line on Complete
    if iteration == total:
        print()


class Maze:
    def __init__(self, x=10, y=10, *args, **kwargs):
        self.x = x
        self.y = y
        self.shape = (x, y)
        self.num_tiles = x * y
        self.genstyle = kwargs.get("genstyle", "default")
        self.start = None
        self.end = None
        self.tiles = np.zeros((x, y), dtype=int)

        self._generate(**kwargs)

    def regenerate(self, *args, **kwargs):
        self.tiles.fill(0)
        self._generate(*args, **kwargs)

    def _generate(self, *args, **kwargs):
        self.genstyle = kwargs.get("genstyle", self.genstyle)

        # Create borders
        self.tiles[0, :] = 1
        self.tiles[-1, :] = 1
        self.tiles[:, 0] = 1
        self.tiles[:, -1] = 1

        # Clear start and end positions
        self.start = (random.randint(1, self.x - 2), 0)
        self.end = (random.randint(1, self.x - 2), self.y - 1)

        self.tiles[self.start] = 0
        self.tiles[self.end] = 0

        def _depth_first_search():
            self.tiles.fill(1)
            shape = list(self.tiles.shape)
            # use an odd shape so that path width is always 1
            if shape[0] % 2 == 0:
                shape[0] -= 1

            if shape[1] % 2 == 0:
                shape[1] -= 1

            # keep track of visited and mark edges as visited
            visited = set()
            for x in range(1, self.shape[0] - 1, 2):
                visited.add((x, 0))
                visited.add((x, self.shape[1] - 1))

            for y in range(1, self.shape[1] - 1, 2):
                visited.add((0, y))
                visited.add((self.shape[0] - 1, y))

            total_to_visit = ((shape[0] - 1) // 2) * ((shape[1] - 1) // 2)
            dont_count_these = len(visited)

            # start and end must be odd to line up with maze
            self.start = (0, random.choice(list(range(1, shape[1] - 1, 2))))
            self.end = (
                self.tiles.shape[0] - 1,
                random.choice(list(range(1, shape[1] - 1, 2))),
            )

            # clear start and end
            self.tiles[self.start] = 0
            self.tiles[self.end] = 0

            # carve out paths using depth-first search algorithm
            stack = []
            if self.start[0] == 0:
                stack.append((1, self.start[1]))
            elif self.start[1] == 0:
                stack.append((self.start[0], 1))

            x, y = int(), int()

            while stack:
                x, y = stack.pop()
                visited.add((x, y))

                # check valid directions
                direction = []
                dx = -2
                if 0 < x + dx < shape[0] and not (x + dx, y) in visited:
                    direction.append((dx, 0))
                dx = 2
                if 0 < x + dx < shape[0] and not (x + dx, y) in visited:
                    direction.append((dx, 0))
                dy = -2
                if 0 < y + dy < shape[1] and not (x, y + dy) in visited:
                    direction.append((0, dy))
                dy = 2
                if 0 < y + dy < shape[1] and not (x, y + dy) in visited:
                    direction.append((0, dy))

                # choose random direction
                if direction:
                    dx, dy = random.choice(direction)
                    if dx < 0 or dy < 0:
                        self.tiles[x + dx : x + 1, y + dy : y + 1] = 0
                    else:
                        self.tiles[x : x + dx + 1, y : y + dy + 1] = 0

                    # build stack
                    stack.append((x, y))
                    stack.append((x + dx, y + dy))

                if (n_visited := len(visited) - dont_count_these) < total_to_visit + 1:
                    printProgressBar(
                        n_visited,
                        total_to_visit,
                        prefix="generating maze... ",
                        suffix=f"{n_visited}/{total_to_visit}",
                        length=50,
                    )

                    # make sure the last printProgressBar is only printed once
                    if n_visited == total_to_visit:
                        dont_count_these -= 1

            # if the maze is even shaped then connect the end
            x, y = self.end
            # print('\n', (x, y), self.end)
            if x == self.shape[0] - 1:
                x -= 1
            elif y == shape[1] - 1:
                y -= 1
            self.tiles[x, y] = 0

        if self.genstyle == "default":
            print('generation type = "default"')

            self.tiles[1:-1, 1:-1] = 1

            # Keep track of covered ground using exploration matrix
            explored = np.ones((self.x, self.y), dtype=int)

            # pre-explore mmaze border (still unexplored while > 0)
            explored[0, :] = 0
            explored[-1, :] = 0
            explored[:, 0] = 0
            explored[:, -1] = 0

            x, y = self.start
            # Starting position 1 tile into maze from entrance
            if x == 0:
                x += 1
            elif x == self.x:
                x -= 1
            if y == 0:
                y += 1
            elif y == self.y:
                y -= 1

            def _get_unexplored_coords(self) -> tuple:
                """returns coords of unexplored tile, or None"""
                for i in range(1, self.x):
                    for j in range(1, self.y):
                        if explored[i, j] > 0:
                            yield (i, j)
                yield (None, None)

            while explored.any() > 0:
                explored[x, y] = 0
                self.tiles[x, y] = 0
                find_unexplored = _get_unexplored_coords(self)

                # Right, left, up, down
                direction = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
                random.shuffle(direction)

                while direction:
                    random.shuffle(direction)
                    dx, dy = direction.pop()
                    if not 0 < dx < self.x:
                        # print(f"[error] pos {dx}, {dy} is outside of maze {self.x}, {self.y}")
                        pass
                    elif not 0 < dy < self.y:
                        # print(f"[error] pos {dx}, {dy} is outside of maze {self.x}, {self.y}")
                        pass

                    # if unexplored then move
                    elif explored[dx, dy] > 0:
                        explored[x - 1 : x + 1, y - 1 : y + 1] = 0
                        x, y = dx, dy
                        break

                    # reposition if all directions are already explored
                    if not direction:
                        x, y = next(find_unexplored)
                        if x == None or y == None:
                            pass
                        else:
                            self.tiles[x, y] = 0

                explored_count = self.num_tiles - np.sum(explored)
                printProgressBar(
                    explored_count,
                    self.num_tiles,
                    f"Generating...",
                    f"{explored_count}/{self.num_tiles}",
                    length=50,
                )

        elif self.genstyle == "depth_first_search":
            _depth_first_search()

        elif self.genstyle == "random tiles":
            print('generation type = "random tiles"')
            walls = np.random.randint(0, 2, (self.x - 2, self.y - 2), dtype=int)
            self.tiles[1:-1, 1:-1] = walls

        elif self.genstyle == "random walls":
            print('generation type = "random walls"')

            wall_count = kwargs.get("wall_count", (self.x + self.y) // 2)
            max_wall_size = kwargs.get("max_wall_size", (min([self.y, self.y]) // 4))

            while wall_count > 0:
                wall_count -= 1
                x = random.randint(1, self.x - 1)
                y = random.randint(1, self.y - 1)
                direction = random.randint(1, 2)
                wall_size = random.randint(1, max_wall_size)

                if direction == 1:
                    for i in range(wall_size):
                        if x + i < self.x:
                            self.tiles[x + i, y] = 1
                        if x - i > 0:
                            self.tiles[x - i, y] = 1

                elif direction == 2:
                    for i in range(wall_size):
                        if y + i < self.y:
                            self.tiles[x, y + i] = 1
                        if y - i > 0:
                            self.tiles[x, y - i] = 1

        else:
            print("[Error] generation type unknown")

        if kwargs.get("fill", False):
            """Narrow pathways by filling in elligible open space"""

            print("Filling in open space!!!!")

            def get_slice(p: tuple) -> np.array:
                return self.tiles[p[0] - 1 : p[0] + 2, p[1] - 1 : p[1] + 2]

            def no_direction(a: np.array) -> bool:
                if a[1, 0] == 0 and a[1, 2] == 0 and a[0, 1] == 0 and a[2, 1] == 0:
                    return True
                else:
                    return False

            def double_wide(a: np.array) -> bool:
                up = np.array([[1, 1, 1], [0, 0, 0], [0, 0, 0]])
                down = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1]])
                left = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]])
                right = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]])
                for d in [up, down, left, right]:
                    if np.array_equal(a, d):
                        return True
                return False

            total_iterations = (self.x - 2) * (self.y - 2) * 2
            i = 0

            # check "double wide"
            for x in range(1, self.x - 1):
                for y in range(1, self.y - 1):
                    i += 1
                    if self.tiles[x, y] == 0:
                        a = get_slice((x, y))
                        if double_wide(a):
                            self.tiles[x, y] = 1

                    printProgressBar(
                        i,
                        total_iterations,
                        length=50,
                        suffix=(f"{i}/{total_iterations}"),
                    )

            # check "no direction"
            for x in range(1, self.x - 1):
                for y in range(1, self.y - 1):
                    i += 1
                    if self.tiles[x, y] == 0:
                        a = get_slice((x, y))
                        if no_direction(a):
                            self.tiles[x, y] = 1

                    printProgressBar(
                        i,
                        total_iterations,
                        length=50,
                        suffix=(f"{i}/{total_iterations}"),
                    )

        # print("Maze generation complete:\n")

    def display(self):
        """Print the maze to the terminal"""

        # formatting
        for x in range(self.x):
            row = []
            line = " "
            for y in range(self.y):
                if (x, y) == self.start:
                    row.append("S")
                elif (x, y) == self.end:
                    row.append("E")
                elif self.tiles[x, y] == 0:
                    row.append(" ")
                elif self.tiles[x, y] == 1:
                    row.append("#")
                else:
                    row.append("?")
            print("  " + line.join(row))


@dataclass
class PathFinderConfig:
    progress_style: Literal["bar", "pygame", "path", "node_count"] = "bar"
    interval: float = 1
    interval_type: Literal["time", "step_count"] = "time"
    patience: float = 0
    step_delay: float = 0


class PathFinder:
    def __init__(
        self,
        maze: Maze | None = None,
        memory_manager: SharedMemoryManager | None = None,
        *,
        config: PathFinderConfig,
    ):
        self._maze = maze
        self.display = None
        self.memory_manager = memory_manager
        self.pos = [0, 0]
        self._data = {}
        self._config = config

        if self.memory_manager is None:
            self.memory_manager = SharedMemoryManager()
            self.memory_manager.start()

    def assign_maze(self, maze: Maze):
        """Assign a new maze AND clear data"""
        self._maze = maze
        # self._data = {}

    def start_pygame_display(self):
        self.display = Process(
            target=pygame_display,
            args=[
                self._data["maze"].dtype,
                self._data["maze_mem"],
                self._data["maze"].shape,
                self._data["path"].dtype,
                self._data["path_mem"],
                self._data["path"].shape,
                self._data["display_state_mem"],
            ],
            daemon=True,
        )
        self.display.start()
        _display_closed.clear()
        threading.Thread(
            target=_watch_display_close,
            args=(self._data["display_state"],),
            daemon=True,
        ).start()

    def solve(self):
        start_time = time.time()
        time.sleep(0.000001)  # prevent division by zero error

        def _setup_solve_data():

            self._data["node_depth"] = 0
            self._data["total_nodes"] = sum([len(x) for x in self._data["nodes"]])
            self._data["node_factorial"] = math.factorial(len(self._data["nodes"]))
            self._data["step_count"] = 0

            if not self._data.get("path_mem", False):
                print("[info] setting up shared memory")
                path_len = len(self._maze.tiles.flat)

                sys.setrecursionlimit(len(self._maze.tiles.flat) * 2)

                self._data["path_mem"] = self.memory_manager.SharedMemory(
                    self._maze.tiles.nbytes * 2
                )
                self._data["path"] = np.ndarray(
                    (path_len, 2), dtype=int, buffer=self._data["path_mem"].buf
                )

                self._data["maze_mem"] = self.memory_manager.SharedMemory(
                    self._maze.tiles.nbytes
                )

                self._data["maze"] = np.ndarray(
                    self._maze.tiles.shape,
                    dtype=self._maze.tiles.dtype,
                    buffer=self._data["maze_mem"].buf,
                )

                # state = running, step_count, step_per_sec
                self._data["display_state_mem"] = self.memory_manager.SharedMemory(
                    (3 * 64)
                )
                self._data["display_state"] = np.ndarray(
                    (3,), dtype="uint64", buffer=self._data["display_state_mem"].buf
                )
                self._data["display_state"][0] = True
                self._data["display_state"][1:] = 0

            self._data["maze"][:] = self._maze.tiles[:]
            self._data["path"].fill(0)

            if self._config.progress_style == "pygame":
                if not self.display:
                    self.start_pygame_display()
                elif not self.display.is_alive():
                    del self.display
                    self.start_pygame_display()
                    _sleep(2)

        def _validate_maze(self) -> bool:
            if not isinstance(self._maze, Maze):
                print(f"[error] {self._maze} is not a {Maze}")
                return False

        def _check_unwalked(x, y, path_number) -> bool:
            if (x, y) in self._data["path"][path_number]:
                return False
            else:
                return True

        def _update_progress(self):
            def _show_progress(self):
                def _node_count():
                    sys.stdout.write(
                        f'\r{self._data["node_depth"]} of {self._data["total_nodes"]} nodes'
                    )
                    sys.stdout.flush()

                def _bar():
                    printProgressBar(
                        len(path),
                        self._data["total_nodes"],
                        prefix="Finding path...",
                        suffix="node depth",
                    )

                def _path():
                    current_time = time.time()
                    self.show_path(path)
                    print(
                        f"Steps: {self._data['step_count']:,} ",
                        f"Time: {(time.time()-start_time):.0f} sec",
                        f"\nSteps/second: {int(self._data['step_count']/(current_time-start_time)):,}",
                    )

                def _pygame():
                    if not self.display:
                        self.start_pygame_display()

                    else:
                        self._data["display_state"][1] = self._data["step_count"]
                        self._data["display_state"][2] = int(
                            self._data["step_count"] / (time.time() - start_time)
                        )
                        formatted_time = time.strftime("%H:%M:%S", time.gmtime())
                        print(f"solving... {formatted_time}", end="\r")

                # call function based on progress style
                {
                    "node_count": _node_count,
                    "bar": _bar,
                    "path": _path,
                    "pygame": _pygame,
                }.get(self._config.progress_style)()

            if self._config.interval_type == "time":
                if (
                    time.time() - self._data.get("progress_timer", start_time)
                    > self._config.interval
                ):
                    _show_progress(self)
                    self._data["progress_timer"] = time.time()

            elif self._config.interval_type == "step_count":
                if self._data["step_count"] % self._config.interval == 0:
                    _show_progress(self)

        def _traverse(self, coords: tuple, path: set) -> bool:
            """Recursively explores the maze, returns True if the end is found,
            returns False when the end cannot be found"""
            # self._data["node_depth"] += 1
            self._data["step_count"] += 1
            path.add(coords)

            _update_progress(self)
            _raise_if_closed()
            if self._config.step_delay:
                _sleep(self._config.step_delay)
            if (
                self._config.patience
                and time.time() - start_time > self._config.patience
            ):
                raise TimeoutError

            if coords == self._maze.end:
                return True

            connections = [c for c in self._data["nodes"][coords] if not c in path]

            # recursively traverse each connection
            for new_coords in connections:
                # set next point in path
                self._data["node_depth"] += 1
                self._data["path"][self._data["node_depth"]] = new_coords

                if _traverse(self, new_coords, path):
                    return True

                else:
                    # remove point from path
                    self._data["path"][self._data["node_depth"]] = (0, 0)
                    self._data["node_depth"] -= 1
                    path.remove(new_coords)

            # Failed to find path at this point
            return False

        # start pathing the maze
        _setup_solve_data()
        path = set()

        self._data["path"][0] = self._maze.start  # first point in path
        try:
            if _traverse(self, self._maze.start, path):
                print("[success] Path found!")

            else:
                print("[fail] No valid path could be found.")

        except TimeoutError:
            print("[timeout] took too long to solve")

        end_time = time.time()

        self._data["display_state"][1] = self._data["step_count"]
        self._data["display_state"][2] = int(
            self._data["step_count"] / (time.time() - start_time)
        )
        self._data["solve_time"] = end_time - start_time

    def create_nodes(self):
        """ Map the maze into a list of nodes"""

        self._data["nodes"] = {}
        i = 0
        map_size = self._maze.x * self._maze.y
        for x in range(self._maze.x):
            _raise_if_closed()
            for y in range(self._maze.y):
                i += 1
                if self._is_node((x, y)):
                    self._data["nodes"][(x, y)] = []
                printProgressBar(
                    i, map_size, "Creating nodes...  ", f"{i}/{map_size}", length=50
                )

        numer_of_nodes = len(self._data["nodes"])
        for i, node in enumerate(self._data["nodes"].keys()):
            _raise_if_closed()
            self._connect_nodes(node)
            printProgressBar(
                i,
                numer_of_nodes - 1,
                "Connecting nodes...",
                f"{i+1}/{numer_of_nodes}",
                length=50,
            )

    def _connect_nodes(self, node: tuple):
        """connect nodes together"""
        x, y = node

        def _down():
            dy = y
            while dy > 0 and self._maze.tiles[x, dy] == 0:
                dy -= 1
                # if self._is_node((x, dy)):
                if (x, dy) in self._data["nodes"]:
                    self._data["nodes"][(x, y)].append((x, dy))
                    break

        def _left():
            dx = x
            while dx > 0 and self._maze.tiles[dx, y] == 0:
                dx -= 1
                # if self._is_node((dx, y)):
                if (dx, y) in self._data["nodes"]:
                    self._data["nodes"][(x, y)].append((dx, y))
                    break

        def _right():
            dx = x
            while dx < self._maze.x - 1 and self._maze.tiles[dx, y] == 0:
                dx += 1
                # if self._is_node((dx, y)):
                if (dx, y) in self._data["nodes"]:
                    self._data["nodes"][(x, y)].append((dx, y))
                    break

        def _up():
            dy = y
            while dy < self._maze.y - 1 and self._maze.tiles[x, dy] == 0:
                dy += 1
                # if self._is_node((x, dy)):
                if (x, dy) in self._data["nodes"]:
                    self._data["nodes"][(x, y)].append((x, dy))
                    break

        # order determines order of pathing
        _down()
        _left()
        _right()
        _up()

    def _is_node(self, coords: tuple) -> bool:
        # The start and end of a maze are nodes automatically
        if coords == self._maze.start or coords == self._maze.end:
            return True

        x, y = coords

        # If all 8 surrounding tiles are clear then ignore
        if not self._maze.tiles[x - 1 : x + 2, y - 1 : y + 2].any() > 0:
            return False

        # Check if the cardinal directions are open
        left, right, up, down = False, False, False, False
        if x > 0 and self._maze.tiles[x - 1, y] == 0:
            left = True
        if x < self._maze.x - 1 and self._maze.tiles[x + 1, y] == 0:
            right = True
        if y > 0 and self._maze.tiles[x, y - 1] == 0:
            down = True
        if y < self._maze.y - 1 and self._maze.tiles[x, y + 1] == 0:
            up = True

        # straight paths and deadends are not nodes, but corners are!
        for xbool in [left, right]:
            for ybool in [up, down]:
                if xbool and ybool:
                    return True

        return False

    def display_nodes(self):
        if not "nodes" in self._data:
            print("[error] cannont display nodes, data missing")
            return

        for x in range(self._maze.x):
            line = [" "]
            for y in range(self._maze.y):
                if self._maze.tiles[x, y] == 1:
                    line.append("#")
                elif (x, y) in self._data["nodes"].keys():
                    line.append("+")
                elif self._maze.tiles[x, y] == 0:
                    line.append(" ")
                else:
                    line.append("e")
            print(" ".join(line))

    def show_path(self, path: tuple = None):
        """Prints to terminal the map with the path :n: drawn on it"""
        if not path is list:
            path = [tuple(p) for p in self._data["path"][:] if tuple(p) != (0, 0)]

        # tile type to character lookup dict
        characters = {0: " ", 1: "#", 2: "2", 3: "."}

        output = []

        def _draw_path_between_points(a, b, maze):
            # if a is None then b should be the start
            if a is None:
                maze[b] = 3

            else:
                dx = 0
                if b[0] > a[0]:
                    dx = 1
                elif b[0] < a[0]:
                    dx = -1

                dy = 0
                if b[1] > a[1]:
                    dy = 1
                elif b[1] < a[1]:
                    dy = -1

                # paint path onto maze
                x, y = a
                while (x, y) != b:
                    x += dx
                    y += dy
                    maze[x, y] = 3

        if path:
            maze = copy.deepcopy(self._maze.tiles)
            point_a = None
            for point_b in path:
                _draw_path_between_points(point_a, point_b, maze)
                point_a = point_b

            for x in range(maze.shape[0]):
                line = [" "]
                for y in range(maze.shape[1]):
                    if (x, y) == path[-1]:
                        line.append("X")
                    else:
                        line.append(characters[maze[x, y]])
                output.append(" ".join(line))

        if output:
            print("\n".join(output))

        else:
            print("[error] No path to display")


def pygame_display(
    maze_dtype: np.dtype,
    maze_mem: SharedMemoryManager.SharedMemory,
    maze_shape: tuple,
    path_dtype: np.dtype,
    path_mem: SharedMemoryManager.SharedMemory,
    path_shape: tuple,
    state_mem: SharedMemoryManager.SharedMemory,
    fps: int = 244,
    window_size: tuple = (1280, 720),
):

    import pygame
    from pygame.locals import SRCALPHA
    from pygame.locals import BLEND_ADD, BLEND_SUB, BLEND_MULT, BLEND_MIN, BLEND_MAX

    maze_raw = np.ndarray(maze_shape, dtype=maze_dtype, buffer=maze_mem.buf)
    path_raw = np.ndarray(path_shape, dtype=path_dtype, buffer=path_mem.buf)

    state = np.ndarray((3,), dtype="uint64", buffer=state_mem.buf)
    maze = np.array(maze_raw)
    path = np.array(path_raw)

    palette = np.array([
        [75, 75, 75],     # 0 floor
        [200, 200, 200],  # 1 wall
        [255, 255, 0],    # 2 error
        [150, 250, 150],  # 3 path
    ], dtype=np.uint8)

    status_bar_h = 20
    margin = 10  # gap between maze edge and window edge

    def _fit_tile_size(win_w, win_h):
        fit = min(
            (win_w - 2 * margin) / maze.shape[0],
            (win_h - status_bar_h - 2 * margin) / maze.shape[1],
        )
        # snap to integer when upscaling so every wall is the same pixel width
        return float(int(fit)) if fit >= 1 else fit

    tile_size = _fit_tile_size(*window_size)
    display_w = round(tile_size * maze.shape[0])
    display_h = round(tile_size * maze.shape[1])

    # grow window to fit if tiles forced >= 1 exceed the requested size
    window_size = (
        max(window_size[0], display_w),
        max(window_size[1], display_h + status_bar_h),
    )
    status_bar_size = (window_size[0], status_bar_h)
    maze_surface_size = (window_size[0], window_size[1] - status_bar_h)
    pad_x = (maze_surface_size[0] - display_w) // 2
    pad_y = (maze_surface_size[1] - display_h) // 2

    clock = pygame.time.Clock()
    screen = pygame.display.set_mode(window_size, pygame.RESIZABLE)
    info_surface = pygame.Surface(status_bar_size)
    maze_surface = pygame.Surface((display_w, display_h))
    path_surface = pygame.Surface((display_w, display_h), flags=SRCALPHA)

    def rotate_color(rate) -> tuple:
        i = 0
        g_offset = math.pi * 2 / 3
        b_offset = math.pi * 4 / 3
        while True:
            # c = i/div * math.pi
            r = int(math.sin(i) * 127) + 128
            g = int(math.sin(i + g_offset) * 127) + 128
            b = int(math.sin(i + b_offset) * 127) + 128
            yield (r, g, b)
            i += rate

    def get_state() -> tuple:
        return tuple(state)

    def _update_maze() -> bool:
        if np.equal(maze, maze_raw).all():
            return False
        else:
            maze[:] = maze_raw[:]
            return True

    def _update_path():
        path[:] = path_raw[:]

    def _draw_tiles():
        rgb = palette[maze]  # shape (W, H, 3)
        src = pygame.surfarray.make_surface(rgb)
        scale_fn = pygame.transform.smoothscale if tile_size < 1 else pygame.transform.scale
        scaled = scale_fn(src, (display_w, display_h))
        maze_surface.blit(scaled, (0, 0))

    def _draw_path(lines_per_color=10):
        points = tuple(
            (x + 0.5, y + 0.5)
            for x, y, in iter(lambda p=iter(path): tuple(next(p)), (0, 0))
        )
        path_surface.fill((0, 0, 0, 0))
        n_points = len(points)
        if n_points < 2:
            return

        native = pygame.Surface(maze.shape, flags=SRCALPHA)
        native.fill((0, 0, 0, 0))
        color_gen = rotate_color(0.02)
        n_colors = n_points // lines_per_color

        for c in range(n_colors):
            i = c * lines_per_color
            pygame.draw.lines(
                native,
                next(color_gen),
                False,
                points[i : i + lines_per_color + 1],
                1,
            )

        if n_points % lines_per_color > 1:
            i = n_colors * lines_per_color
            pygame.draw.lines(
                native, next(color_gen), False, points[i:], 1
            )

        scale_fn = pygame.transform.smoothscale if tile_size < 1 else pygame.transform.scale
        scaled = scale_fn(native, (display_w, display_h))
        path_surface.blit(scaled, (0, 0))

    def _draw_info():
        info = get_state()
        current_fps = clock.get_fps()
        fps_font = pygame.font.SysFont("times new roman", 16)
        f_surf = fps_font.render(
            f"FPS: {current_fps:.>6.1f} steps/sec: {info[2]:.>9,d} steps: {info[1]:,}",
            True,
            (200, 200, 200),
            (0, 0, 0),
        )
        info_surface.fill((0, 0, 0))
        info_surface.blit(f_surf, (0, 0))

    def _handle_events():
        nonlocal tile_size, display_w, display_h, pad_x, pad_y
        nonlocal window_size, maze_surface_size, status_bar_size
        nonlocal maze_surface, path_surface, info_surface

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                state[0] = False
            elif event.type == pygame.VIDEORESIZE:
                window_size = (event.w, event.h)
                tile_size = _fit_tile_size(*window_size)
                display_w = round(tile_size * maze.shape[0])
                display_h = round(tile_size * maze.shape[1])
                status_bar_size = (window_size[0], status_bar_h)
                maze_surface_size = (window_size[0], window_size[1] - status_bar_h)
                pad_x = (maze_surface_size[0] - display_w) // 2
                pad_y = (maze_surface_size[1] - display_h) // 2
                info_surface = pygame.Surface(status_bar_size)
                maze_surface = pygame.Surface((display_w, display_h))
                path_surface = pygame.Surface((display_w, display_h), flags=SRCALPHA)
                screen.fill((0, 0, 0))
                _draw_tiles()

    pygame.init()
    screen.fill((0, 0, 0))

    _draw_tiles()

    while state[0] == True:
        _handle_events()
        if _update_maze():
            _draw_tiles()

        _update_path()
        _draw_path()
        _draw_info()

        screen.blit(maze_surface, (pad_x, pad_y))
        screen.blit(path_surface, (pad_x, pad_y))
        screen.blit(info_surface, (0, window_size[1] - status_bar_size[1]))

        clock.tick(fps)
        pygame.display.flip()

    pygame.quit()


@dataclass
class Args:
    size: int = 10
    genstyle: Literal["default", "depth_first_search", "random tiles", "random walls"] = "depth_first_search"
    progress: Literal["bar", "path", "node_count", "pygame"] = "path"
    iterations: int = 1
    delay: float = 0.0


def main(args: Args):
    guy = None
    i = 0
    try:
        while args.iterations == 0 or i < args.iterations:
            i += 1

            use_terminal = args.progress != "pygame"

            test_maze = Maze(args.size, args.size, genstyle=args.genstyle)
            if use_terminal:
                test_maze.display()

            _sleep(2)

            if guy is None:
                guy = PathFinder(
                    test_maze,
                    config=PathFinderConfig(
                        progress_style=args.progress,
                        interval_type="time",
                        interval=1,
                        step_delay=args.delay,
                    ),
                )
            else:
                guy.assign_maze(test_maze)

            guy.create_nodes()
            if use_terminal:
                guy.display_nodes()

            _sleep(2)

            print("\n\nFinding path...")
            guy.solve()
            if use_terminal:
                guy.show_path()

            print(
                f'[results] Steps: {guy._data["step_count"]}',
                f'Elapse Time: {guy._data["solve_time"]}',
            )

            _sleep(5)
    except DisplayClosed:
        print("\n[exit] pygame window closed")
    finally:
        if guy is not None and guy.display is not None:
            guy._data["display_state"][0] = 0
            guy.display.join(timeout=2)
