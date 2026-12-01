import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s6_body  # noqa: E402
import s6_place  # noqa: E402
import s7_avatar  # noqa: E402


@pytest.mark.parametrize("stage", [s6_body, s6_place, s7_avatar])
def test_stage_succeeds_with_no_people(stage, tmp_path, monkeypatch, capsys):
    """A clip where nobody is tracked or kept still packages (S9a): the people stages finish instead of failing."""
    (tmp_path / "S2").mkdir()
    (tmp_path / "S2" / "tracks.json").write_text(json.dumps({"width": 1280, "height": 720, "instances": [
        {"id": "o1", "label": "other", "prompt": "dog", "visible": [[0, 9]], "boxes": []}]}))
    (tmp_path / "S3").mkdir()
    (tmp_path / "S3" / "cameras.json").write_text(json.dumps({"frames": []}))
    (tmp_path / "S6" / "body").mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", ["stage", "--work", str(tmp_path)])
    stage.main()
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["pct"] == 100
