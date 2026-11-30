import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2_masks import dilate, join_chunks, load_prompts, to_ranges  # noqa: E402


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


def test_join_chunks_links_tracks_across_a_boundary():
    def track(prompt, f0, f1, box):
        return {"prompt": prompt, "frames": list(range(f0, f1 + 1)), "boxes": [[f, *box] for f in range(f0, f1 + 1)],
                "scores": [0.9] * (f1 - f0 + 1)}
    tracks = {4: track("person", 805, 899, [100, 100, 200, 400]),  # crosses the boundary at 900...
              1000: track("person", 900, 981, [102, 101, 203, 402]),  # ...and continues here
              5: track("person", 811, 899, [600, 100, 700, 400]),  # leaves at the boundary, nobody nearby after
              1001: track("person", 900, 950, [900, 100, 1000, 400]),  # someone else, elsewhere
              6: track("dog", 850, 899, [300, 300, 350, 350]), 1002: track("person", 900, 920, [300, 300, 350, 350])}
    assert join_chunks(tracks, [900]) == [(4, 1000)]
    assert sorted(tracks) == [4, 5, 6, 1001, 1002]
    assert tracks[4]["frames"] == list(range(805, 982)) and len(tracks[4]["boxes"]) == 177
