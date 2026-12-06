"""Race tracks built from straights and arcs.

"oval" is highway-env's racetrack-oval (built by highway-env itself).
"monza" is a scaled-down Monza, laid out below as a list of pieces.
"mixed" picks one of them at random every episode (MIXED_TRACK_WEIGHTS), so
a single model learns to drive all of them.

A layout is driven like a turtle: start at the origin heading along +x
and follow the pieces in order. The pieces named in CLOSING_STRAIGHTS
have their lengths solved so the lap closes exactly, so the other pieces
can be tuned freely. Turns use screen directions: highway-env draws +y
downwards, so a "right" turn is clockwise on screen, like the real track.
"""
import numpy as np
from highway_env.road.lane import CircularLane, LineType, StraightLane
from highway_env.road.road import RoadNetwork


TRACKS = ("oval", "monza")  # real tracks
TRACK_CHOICES = TRACKS + ("mixed",)  # what config["track"] / F1_TRACK accept
# Chance of each track per episode when the track is "mixed".
MIXED_TRACK_WEIGHTS = {"oval": 0.5, "monza": 0.5}
LANE_WIDTH = 5.0  # metres, same as the oval

# ---- Monza -----------------------------------------------------------------
# Fitted to the real centreline (TUMFTM racetrack-database, Monza.csv) at
# 1:4 scale (real lap 5.79 km, this one 1.47 km): every corner turns the
# real angle, and straights and corner lengths are the real ones x 0.25.
# Corners can't be scaled that far or they'd be impossible at these speeds,
# so no radius (track middle) is below 16 m, 11 m on the inside lane (the
# oval's tightest is 20 m, 15 m inside). That makes the chicanes a bit
# bigger than true scale.
# (name, kind, length in m for straights / (radius m, degrees) for arcs).
# Degrees: positive = right turn, negative = left.
MONZA_LAYOUT = (
    ("start straight", "straight", 160.0),  # grid + start line live here
    ("main straight", "straight", None),  # solved: closes the lap along the straight
    ("Rettifilo 1", "arc", (16.0, 79.9)),
    ("Rettifilo 2", "arc", (16.0, -100.2)),
    ("to Curva Grande", "straight", 12.5),
    ("Curva Grande", "arc", (97.0, 100.3)),
    ("to Roggia", "straight", None),  # solved: closes the lap sideways
    ("Roggia 1", "arc", (16.0, -65.0)),
    ("Roggia 2", "arc", (24.9, 51.4)),
    ("to Lesmo", "straight", 55.0),
    ("Lesmo 1", "arc", (22.2, 103.0)),
    ("between Lesmos", "straight", 51.2),
    ("Lesmo 2", "arc", (17.3, 66.2)),
    ("Serraglio", "straight", 87.5),
    ("Serraglio kink", "arc", (59.9, -11.9)),
    ("to Ascari", "straight", 149.9),
    ("Ascari 1", "arc", (16.5, -54.1)),
    ("Ascari 2", "arc", (33.5, 57.6)),
    ("Ascari 3", "arc", (17.7, -46.4)),
    ("back straight", "straight", 232.4),  # parallel to the main straight
    ("Parabolica", "arc", (33.1, 179.2)),
)
CLOSING_STRAIGHTS = ("main straight", "to Roggia")

# Race length in seconds per track. The oval lap is ~330 m.
RACE_DURATIONS = {"oval": 120, "monza": 200}  # ~8 oval laps, ~3.5 Monza laps (at 25-27 m/s)


def pick_track(track, rng):
    """The real track to build: `track` itself, or a random one for "mixed"."""
    if track not in TRACK_CHOICES:
        raise ValueError(f"Unknown track {track!r}; choose one of {TRACK_CHOICES}")
    if track != "mixed":
        return track
    names = list(MIXED_TRACK_WEIGHTS)
    weights = np.array([MIXED_TRACK_WEIGHTS[name] for name in names], dtype=float)
    return names[int(rng.choice(len(names), p=weights / weights.sum()))]


def _direction(heading):
    return np.array([np.cos(heading), np.sin(heading)])


def _walk(layout, straight_lengths):
    """Yield (name, kind, start, heading, params) for every piece."""
    position = np.zeros(2)
    heading = 0.0
    for name, kind, params in layout:
        if kind == "straight":
            length = straight_lengths.get(name, params)
            yield name, kind, position.copy(), heading, length
            position = position + length * _direction(heading)
        elif kind == "arc":
            radius, degrees = params
            angle = np.deg2rad(degrees)
            side = np.sign(angle)  # +1 right (heading grows), -1 left
            normal = _direction(heading + side * np.pi / 2)
            centre = position + radius * normal
            yield name, kind, position.copy(), heading, (radius, angle, centre)
            heading = heading + angle
            position = centre - radius * _direction(heading + side * np.pi / 2)
        else:
            raise ValueError(f"Unknown piece kind {kind!r} in {name!r}")
    yield "end", "end", position, heading, None


def solve_closing_lengths(layout=MONZA_LAYOUT, closing=CLOSING_STRAIGHTS):
    """Lengths for the closing straights that bring the lap back to the start."""
    total_turn = sum(params[1] for _, kind, params in layout if kind == "arc")
    if not np.isclose(abs(total_turn), 360.0):
        raise ValueError(f"Turns must add up to 360 degrees, got {total_turn}")

    zeros = {name: 0.0 for name in closing}
    *_, (_, _, end_without, _, _) = _walk(layout, zeros)
    headings = {
        name: heading
        for name, _, _, heading, _ in _walk(layout, zeros)
        if name in closing
    }
    # Position is linear in straight lengths: end = end_without + sum(L * dir).
    matrix = np.column_stack([_direction(headings[name]) for name in closing])
    lengths = np.linalg.solve(matrix, -end_without)
    if np.any(lengths <= 0):
        raise ValueError(
            f"Layout doesn't close with positive straights: {dict(zip(closing, lengths))}"
        )
    return dict(zip(closing, lengths))


def _node_names(count):
    letters = "abcdefghijklmnopqrstuvwxyz"
    return [letters[i] if i < 26 else f"n{i}" for i in range(count)]


def _line_types(lane, no_lanes):
    first = LineType.CONTINUOUS if lane == 0 else LineType.STRIPED
    last = LineType.CONTINUOUS if lane == no_lanes - 1 else LineType.NONE
    if no_lanes == 1:
        return LineType.CONTINUOUS, LineType.CONTINUOUS
    return first, last


def build_network(layout, no_lanes, closing=CLOSING_STRAIGHTS, speed_limit=10.0):
    """RoadNetwork for a looped layout, `no_lanes` lanes side by side.

    Pieces are joined a->b->c->...->a, so the first piece is ("a", "b")
    like the oval's start straight. The layout traces the middle of the
    track; lane 0 is the leftmost lane and lane i sits i lane-widths to its
    right, the same way round on every piece, so each lane continues into
    the same lane of the next piece.
    """
    lengths = solve_closing_lengths(layout, closing)
    pieces = [piece for piece in _walk(layout, lengths) if piece[1] != "end"]
    nodes = _node_names(len(pieces))
    network = RoadNetwork()
    for index, (_, kind, start, heading, params) in enumerate(pieces):
        start_node, end_node = nodes[index], nodes[(index + 1) % len(pieces)]
        right = _direction(heading + np.pi / 2)
        for lane in range(no_lanes):
            offset = (lane - (no_lanes - 1) / 2) * LANE_WIDTH  # + = right of the middle
            line_types = _line_types(lane, no_lanes)
            if kind == "straight":
                lane_start = start + offset * right
                # +1 m overlap, as on the oval, so there's no gap between pieces.
                lane_end = lane_start + (params + 1.0) * _direction(heading)
                road_lane = StraightLane(
                    lane_start, lane_end, width=LANE_WIDTH,
                    line_types=line_types, speed_limit=speed_limit,
                )
            else:
                radius, angle, centre = params
                side = np.sign(angle)
                start_phase = np.arctan2(*(start + offset * right - centre)[::-1])
                road_lane = CircularLane(
                    centre,
                    radius - side * offset,  # right turns: lanes further right are inside
                    start_phase,
                    start_phase + angle,
                    clockwise=bool(side > 0),  # highway-env "clockwise" = angle grows
                    width=LANE_WIDTH,
                    line_types=line_types,
                    speed_limit=speed_limit,
                )
            network.add_lane(start_node, end_node, road_lane)
    return network


LAYOUTS = {"monza": MONZA_LAYOUT}


def build_road_network(track, no_lanes):
    """RoadNetwork for a track from LAYOUTS ("oval" is built by highway-env)."""
    return build_network(LAYOUTS[track], no_lanes)


def monza_network(no_lanes):
    return build_road_network("monza", no_lanes)


def track_bounds(network):
    """(centre, size) of the box around the track's outer edges, in metres."""
    edges = np.array(
        [
            lane.position(s, side * lane.width_at(s) / 2)
            for to_nodes in network.graph.values()
            for lanes in to_nodes.values()
            for lane in lanes
            for s in np.linspace(0.0, lane.length, 10)
            for side in (-1.0, 1.0)
        ]
    )
    low, high = edges.min(axis=0), edges.max(axis=0)
    return (low + high) / 2, high - low


def lap_length(network):
    """Centreline length of one lap (average over the lanes)."""
    lanes = [lanes for to_nodes in network.graph.values() for lanes in to_nodes.values()]
    return float(sum(np.mean([lane.length for lane in group]) for group in lanes))
