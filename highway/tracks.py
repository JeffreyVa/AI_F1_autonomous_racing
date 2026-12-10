"""Race tracks built from straights and arcs.

"oval" is highway-env's racetrack-oval (built by highway-env itself).
"monza", "silverstone", "shanghai", "spa" and "hungaroring" are the real tracks at real size,
laid out below as lists of pieces.
"mixed" picks one of them at random every episode (MIXED_TRACK_WEIGHTS), so
a single model learns to drive all of them.

A layout is driven like a turtle: start at the origin heading along +x
and follow the pieces in order. Each layout names two closing straights
(LAYOUTS) whose lengths are solved so the lap closes exactly, so the other
pieces can be tuned freely. Turns use screen directions: highway-env draws +y
downwards, so a "right" turn is clockwise on screen, like the real track.
"""
import numpy as np
from highway_env.road.lane import CircularLane, LineType, StraightLane
from highway_env.road.road import RoadNetwork


TRACKS = ("oval", "monza", "silverstone", "shanghai", "spa", "hungaroring")  # real tracks
TRACK_CHOICES = TRACKS + ("mixed",)  # what config["track"] / F1_TRACK accept
# Chance of each track per episode when the track is "mixed". The oval is
# left out: next to the real-size tracks (330 m vs 5.5-5.9 km a lap) it's a
# toy. It can still be picked on its own (F1_TRACK=oval). The Hungaroring is
# left out on purpose: it's the held-out test track.
# Monza gets extra practice: its Rettifilo chicane (a hard right-left flip
# after the 1.1 km main straight) is the one corner runs keep losing.
MIXED_TRACK_WEIGHTS = {"monza": 0.4, "silverstone": 0.2, "shanghai": 0.2, "spa": 0.2}
LANE_WIDTH = 5.0  # metres, same as the oval

# ---- Monza, Silverstone, Shanghai, Spa, Hungaroring -----------------------------------------
# Real size (1:1), fitted to the real centrelines (TUMFTM racetrack-database).
# The sim car (5 x 2 m) and track (3 x 5 m lanes = 15 m) are about the size of
# an F1 car and a real track (12-14 m wide), so nothing is scaled.
# Fitting: the centreline is split into straights and corners by curvature.
# Every piece turns its real angle and has its real length. Corners whose
# radius changes along the way (spirals, double apexes) are split into parts
# ("... a", "... b") with their own radii. "Straights" that bend more than
# 1.5 deg are gentle arcs (radius in the hundreds or thousands of metres).
# Two straights per track are solved so the lap closes exactly; they move by
# under 30 m from their real lengths. No radius is below 16 m (11 m on the
# inside lane); only ~18 m of Shanghai's snail is tighter than that in reality.
# Monza's corners keep their real names; on the other tracks corner numbers
# follow the fit, not the official turn numbers.
# (name, kind, length in m for straights / (radius m, degrees) for arcs).
# Degrees: positive = right turn, negative = left.
MONZA_LAYOUT = (
    ('start straight', 'straight', 160.0),
    ('main straight', 'straight', None),
    ('Rettifilo 1 a', 'arc', (74.9, 22.9)),
    ('Rettifilo 1 b', 'arc', (16.0, 47.1)),
    ('Rettifilo 1 c', 'arc', (27.0, 25.5)),
    ('Rettifilo 2 a', 'arc', (20.3, -75.7)),
    ('Rettifilo 2 b', 'arc', (57.7, -39.7)),
    ('to Curva Grande', 'straight', 52.0),
    ('Curva Grande 1', 'arc', (307.6, 18.6)),
    ('Curva Grande bend 1', 'arc', (2980.8, 2.2)),
    ('Curva Grande 2', 'arc', (320.0, 68.7)),
    ('Curva Grande bend 2', 'arc', (787.6, 2.3)),
    ('Curva Grande exit', 'arc', (506.6, 5.2)),
    ('to Roggia', 'arc', (3989.4, 5.3)),
    ('Roggia 1 a', 'arc', (60.8, -35.8)),
    ('Roggia 1 b', 'arc', (31.1, -36.8)),
    ('Roggia 2 a', 'arc', (32.1, 39.2)),
    ('Roggia 2 b', 'arc', (59.7, 26.9)),
    ('Roggia exit kink', 'arc', (325.3, -7.0)),
    ('to Lesmo', 'straight', None),
    ('Lesmo 1', 'arc', (94.3, 99.7)),
    ('between Lesmos', 'straight', 202.0),
    ('Lesmo 2', 'arc', (69.3, 67.8)),
    ('Serraglio', 'arc', (4233.5, -4.7)),
    ('Serraglio kink', 'arc', (542.9, -5.1)),
    ('to Ascari', 'arc', (11933.2, -2.9)),
    ('Ascari 1', 'arc', (70.4, -55.4)),
    ('Ascari 2', 'arc', (121.3, 61.4)),
    ('Ascari 3 a', 'arc', (57.5, -25.9)),
    ('Ascari 3 b', 'arc', (101.1, -20.4)),
    ('back straight', 'arc', (32125.1, -1.6)),
    ('Parabolica a', 'arc', (99.5, 133.7)),
    ('Parabolica b', 'arc', (239.4, 44.5)),
)
CLOSING_STRAIGHTS = ('main straight', 'to Lesmo')  # Monza's

SILVERSTONE_LAYOUT = (
    ('start straight', 'straight', 160.0),
    ('main straight', 'straight', None),
    ('T1a', 'arc', (70.4, 30.9)),
    ('T1b', 'arc', (144.1, 25.4)),
    ('bend 1', 'arc', (1886.7, 2.9)),
    ('T2', 'arc', (186.4, -44.3)),
    ('bend 2', 'arc', (3041.1, -2.6)),
    ('T3a', 'arc', (63.8, 39.5)),
    ('T3b', 'arc', (20.7, 33.2)),
    ('T3c', 'arc', (62.7, 40.2)),
    ('straight 1', 'straight', None),
    ('T4a', 'arc', (62.5, -40.3)),
    ('T4b', 'arc', (16.0, -42.6)),
    ('T4c', 'arc', (39.6, -43.5)),
    ('T4d', 'arc', (217.9, -40.5)),
    ('T4e', 'arc', (81.7, -43.5)),
    ('straight 2', 'straight', 592.0),
    ('T5a', 'arc', (104.8, -42.6)),
    ('T5b', 'arc', (50.8, -42.8)),
    ('T5c', 'arc', (81.4, -42.2)),
    ('T6a', 'arc', (108.6, 40.1)),
    ('T6b', 'arc', (61.5, 162.1)),
    ('straight 3', 'straight', 100.0),
    ('T7a', 'arc', (280.1, 27.0)),
    ('T7b', 'arc', (171.4, 28.8)),
    ('bend 3', 'arc', (9520.9, 2.3)),
    ('T8', 'arc', (131.9, 77.3)),
    ('bend 4', 'arc', (1485.2, 14.9)),
    ('T9', 'arc', (205.1, -30.2)),
    ('T10', 'arc', (89.7, 53.6)),
    ('straight 4', 'straight', 48.0),
    ('T11', 'arc', (130.1, -60.7)),
    ('T12a', 'arc', (83.0, 67.6)),
    ('T12b', 'arc', (155.8, 33.8)),
    ('T13', 'arc', (159.8, -33.0)),
    ('bend 5', 'arc', (7729.2, 5.3)),
    ('T14', 'arc', (101.8, 122.8)),
    ('bend 6', 'arc', (565.7, -4.7)),
    ('T15', 'arc', (482.5, -11.6)),
    ('straight 5', 'straight', 168.0),
    ('T16a', 'arc', (67.2, -27.3)),
    ('T16b', 'arc', (20.5, -33.6)),
    ('T16c', 'arc', (51.7, -33.3)),
    ('T17a', 'arc', (53.1, 41.0)),
    ('T17b', 'arc', (32.2, 46.3)),
    ('T17c', 'arc', (197.6, 41.2)),
    ('T17d', 'arc', (69.1, 43.1)),
)
SILVERSTONE_CLOSING = ('main straight', 'straight 1')

SHANGHAI_LAYOUT = (
    ('start straight', 'straight', 160.0),
    ('main straight', 'straight', None),
    ('T1a', 'arc', (116.7, 44.2)),
    ('T1b', 'arc', (85.9, 89.4)),
    ('T1c', 'arc', (52.4, 87.6)),
    ('T1d', 'arc', (37.2, 89.3)),
    ('T2a', 'arc', (49.2, -39.6)),
    ('T2b', 'arc', (20.2, -45.3)),
    ('T2c', 'arc', (45.4, -37.9)),
    ('T2d', 'arc', (26.6, -43.1)),
    ('T2e', 'arc', (93.4, -81.0)),
    ('straight 1', 'straight', 236.0),
    ('T3', 'arc', (165.5, 22.2)),
    ('straight 2', 'straight', 166.0),
    ('T4a', 'arc', (48.3, 42.7)),
    ('T4b', 'arc', (27.4, 45.9)),
    ('T4c', 'arc', (16.2, 35.3)),
    ('T4d', 'arc', (168.6, 44.2)),
    ('straight 3', 'straight', 164.0),
    ('T5', 'arc', (133.6, -126.3)),
    ('straight 4', 'straight', None),
    ('T6a', 'arc', (120.1, 43.9)),
    ('T6b', 'arc', (72.7, 44.2)),
    ('T6c', 'arc', (105.7, 43.4)),
    ('straight 5', 'straight', 32.0),
    ('T7a', 'arc', (51.1, -71.7)),
    ('T7b', 'arc', (26.0, -39.6)),
    ('T7c', 'arc', (112.5, -38.7)),
    ('T7d', 'arc', (78.1, -36.7)),
    ('straight 6', 'straight', 398.0),
    ('T8a', 'arc', (45.2, -40.5)),
    ('T8b', 'arc', (16.0, -33.1)),
    ('T8c', 'arc', (42.7, -40.3)),
    ('T9a', 'arc', (44.2, 83.1)),
    ('T9b', 'arc', (78.7, 125.1)),
    ('T9c', 'arc', (123.1, 83.8)),
    ('straight 7', 'straight', 1162.0),
    ('T10a', 'arc', (54.2, 40.1)),
    ('T10b', 'arc', (16.0, 81.5)),
    ('T10c', 'arc', (51.6, 33.3)),
    ('bend 1', 'arc', (399.0, -3.4)),
    ('T11', 'arc', (138.0, 27.4)),
    ('straight 8', 'straight', 218.0),
    ('T12', 'arc', (51.2, -69.4)),
)
SHANGHAI_CLOSING = ('main straight', 'straight 4')

SPA_LAYOUT = (
    ('start straight', 'straight', 160.0),
    ('main straight', 'straight', None),
    ('T1a', 'arc', (55.2, 35.3)),
    ('T1b', 'arc', (28.3, 36.4)),
    ('T1c', 'arc', (16.0, 37.5)),
    ('T1d', 'arc', (51.9, 37.5)),
    ('bend 1', 'arc', (1176.6, 12.7)),
    ('T2', 'arc', (342.8, 8.0)),
    ('straight 1', 'straight', 276.0),
    ('T3', 'arc', (181.3, -19.6)),
    ('T4', 'arc', (169.2, 54.9)),
    ('T5', 'arc', (179.7, -25.5)),
    ('bend 2', 'arc', (8723.6, 1.6)),
    ('T6', 'arc', (341.2, 13.4)),
    ('straight 2', 'straight', 730.0),
    ('T7', 'arc', (65.8, 80.1)),
    ('T8', 'arc', (65.9, -76.6)),
    ('straight 3', 'straight', 50.0),
    ('T9', 'arc', (87.0, 69.8)),
    ('straight 4', 'straight', 258.0),
    ('T10', 'arc', (62.4, 185.7)),
    ('bend 3', 'arc', (1354.3, -3.2)),
    ('T11', 'arc', (82.4, -77.8)),
    ('bend 4', 'arc', (2236.1, 10.2)),
    ('T12', 'arc', (117.2, -76.3)),
    ('straight 5', 'straight', 26.0),
    ('T13', 'arc', (173.8, -73.2)),
    ('straight 6', 'straight', None),
    ('T14', 'arc', (91.6, 102.6)),
    ('T15', 'arc', (88.5, -91.8)),
    ('straight 7', 'straight', 154.0),
    ('T16a', 'arc', (84.7, 29.8)),
    ('T16b', 'arc', (47.9, 33.5)),
    ('T16c', 'arc', (82.2, 30.7)),
    ('bend 5', 'arc', (2488.5, -1.9)),
    ('T17', 'arc', (117.6, 76.0)),
    ('bend 6', 'arc', (1254.6, 1.8)),
    ('T18', 'arc', (397.1, 21.1)),
    ('bend 7', 'arc', (1770.5, 2.9)),
    ('T19', 'arc', (363.8, 15.7)),
    ('bend 8', 'arc', (5438.2, 1.8)),
    ('T20', 'arc', (295.7, -37.6)),
    ('straight 8', 'straight', 136.0),
    ('T21', 'arc', (163.9, -45.4)),
    ('straight 9', 'straight', 196.0),
    ('T22', 'arc', (416.4, 11.6)),
    ('bend 9', 'arc', (2713.9, 3.6)),
    ('T23a', 'arc', (54.4, 37.9)),
    ('T23b', 'arc', (16.0, 30.4)),
    ('T23c', 'arc', (35.2, 35.8)),
    ('T24', 'arc', (31.9, -129.4)),
)
SPA_CLOSING = ('main straight', 'straight 6')

# Hungaroring: held out. Never in the training mix, only evaluated, to test
# whether the model can drive a track it has never seen.
HUNGARORING_LAYOUT = (
    ('start straight', 'straight', 160.0),
    ('main straight', 'straight', None),
    ('T1a', 'arc', (72.6, 37.9)),
    ('T1b', 'arc', (24.9, 32.2)),
    ('T1c', 'arc', (16.0, 35.8)),
    ('T1d', 'arc', (87.1, 38.2)),
    ('T1e', 'arc', (282.5, 36.1)),
    ('straight 1', 'straight', 178.0),
    ('T2a', 'arc', (72.2, -41.3)),
    ('T2b', 'arc', (52.5, -78.5)),
    ('T2c', 'arc', (82.6, -37.4)),
    ('straight 2', 'straight', 60.0),
    ('T3', 'arc', (84.9, 55.4)),
    ('straight 3', 'straight', 300.0),
    ('T4', 'arc', (327.2, 17.5)),
    ('T5', 'arc', (74.0, -58.9)),
    ('straight 4', 'straight', 120.0),
    ('T6a', 'arc', (69.5, 113.7)),
    ('T6b', 'arc', (189.8, 38.0)),
    ('straight 5', 'straight', None),
    ('T7a', 'arc', (50.8, 49.7)),
    ('T7b', 'arc', (34.0, 37.0)),
    ('T8a', 'arc', (26.6, -34.4)),
    ('T8b', 'arc', (75.7, -24.2)),
    ('straight 6', 'straight', 94.0),
    ('T9', 'arc', (77.0, -68.5)),
    ('straight 7', 'straight', 30.0),
    ('T10a', 'arc', (86.7, 31.7)),
    ('T10b', 'arc', (44.1, 28.6)),
    ('T10c', 'arc', (80.3, 32.8)),
    ('straight 8', 'straight', 98.0),
    ('T11', 'arc', (133.3, -43.0)),
    ('straight 9', 'straight', 68.0),
    ('T12', 'arc', (100.4, 75.3)),
    ('straight 10', 'straight', 306.0),
    ('T13a', 'arc', (57.6, 37.8)),
    ('T13b', 'arc', (23.5, 29.3)),
    ('T13c', 'arc', (73.5, 29.6)),
    ('straight 11', 'straight', 68.0),
    ('T14', 'arc', (237.7, -10.6)),
    ('bend 1', 'arc', (597.2, 2.3)),
    ('T15a', 'arc', (54.6, -75.6)),
    ('T15b', 'arc', (37.0, -71.1)),
    ('T15c', 'arc', (70.8, -37.2)),
    ('bend 2', 'arc', (2276.1, 2.4)),
    ('T16a', 'arc', (67.7, 133.7)),
    ('T16b', 'arc', (100.3, 45.7)),
)
HUNGARORING_CLOSING = ('main straight', 'straight 5')

# Race length in seconds per track. The oval lap is ~330 m.
# ~8 oval laps; 2 laps of the real tracks (5.4-7.0 km at ~30 m/s).
RACE_DURATIONS = {"oval": 120, "monza": 400, "silverstone": 400, "shanghai": 400, "spa": 480, "hungaroring": 320}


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


# track -> (layout, closing straights)
LAYOUTS = {
    "monza": (MONZA_LAYOUT, CLOSING_STRAIGHTS),
    "silverstone": (SILVERSTONE_LAYOUT, SILVERSTONE_CLOSING),
    "shanghai": (SHANGHAI_LAYOUT, SHANGHAI_CLOSING),
    "spa": (SPA_LAYOUT, SPA_CLOSING),
    "hungaroring": (HUNGARORING_LAYOUT, HUNGARORING_CLOSING),
}


def build_road_network(track, no_lanes):
    """RoadNetwork for a track from LAYOUTS ("oval" is built by highway-env)."""
    layout, closing = LAYOUTS[track]
    return build_network(layout, no_lanes, closing)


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
