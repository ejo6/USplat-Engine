import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2_masks import dilate, link_tracks, load_prompts, to_ranges  # noqa: E402


def test_to_ranges():
    assert to_ranges([]) == []
    assert to_ranges([3]) == [[3, 3]]
    assert to_ranges([0, 1, 2, 5, 6, 9]) == [[0, 2], [5, 6], [9, 9]]


def test_dilate_grows_by_px():
    m = torch.zeros(21, 21, dtype=torch.bool)
    m[10, 10] = True
    d = dilate(m, 3)
    assert d.sum() == 7 * 7 and d[7, 7] and not d[6, 10]
    assert torch.equal(dilate(m, 0), m)


def test_load_prompts():
    assert load_prompts("person") == {"person": "person"}
    assert load_prompts(" Person, dog,,car ") == {"person": "person", "dog": "other", "car": "other"}


def track(f0, f1, box, prompt="person"):
    return {"prompt": prompt, "frames": list(range(f0, f1 + 1)), "boxes": [[f, *box] for f in range(f0, f1 + 1)],
            "scores": [0.9] * (f1 - f0 + 1)}


def test_link_tracks_joins_one_person_and_keeps_people_apart():
    tracks = {
        4: track(805, 899, [100, 100, 200, 400]), 1000: track(900, 981, [102, 101, 203, 402]),  # chunk boundary
        1: track(0, 862, [1235, 225, 1279, 293]), 14: track(910, 1000, [1201, 305, 1279, 719]),  # out right, back in
        7: track(0, 300, [500, 100, 600, 400]), 8: track(280, 600, [505, 100, 605, 400]),  # two ids, same box at once
        9: track(0, 100, [400, 100, 450, 200]),  # on screen with 7 in another place: never joins 7's group...
        10: track(120, 200, [420, 100, 470, 200]),  # ...even via 10, which would otherwise join 9 (gap, same spot)
        11: track(990, 1100, [100, 100, 200, 400], prompt="dog"),  # another prompt
    }
    merged = link_tracks(tracks, 1280, 720)
    assert merged == {4: [1000], 1: [14], 8: [7], 9: [10]}
    assert sorted(tracks) == [1, 4, 8, 9, 11]
    assert tracks[8]["frames"] == list(range(0, 601)) and tracks[8]["boxes"][290][1:] == [505, 100, 605, 400]
    assert tracks[1]["frames"][-1] == 1000 and len(tracks[1]["boxes"]) == len(tracks[1]["frames"])


def test_link_tracks_needs_place_or_edge_and_a_short_gap():
    tracks = {1: track(0, 100, [100, 100, 200, 400]), 2: track(120, 200, [900, 100, 1000, 400]),  # far, no edge
              3: track(300, 400, [600, 100, 700, 400]), 4: track(500, 600, [600, 100, 700, 400])}  # gap 99 > 60
    assert link_tracks(tracks, 1280, 720) == {} and len(tracks) == 4
