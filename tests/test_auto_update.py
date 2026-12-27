"""The scheduled data update: which steps are due, and when."""
import json
from datetime import datetime

from src.pitwall import auto_update


def _season(tmp_path, monkeypatch, done=None):
    season = {"rounds": [
        {"round": 20, "sessions": {"Practice 1": "2026-11-06 15:30:00", "Qualifying": "2026-11-07 18:00:00", "Race": "2026-11-08 17:00:00"}},
        {"round": 21, "sessions": {"Practice 1": "2026-11-20 00:30:00", "Practice 2": "2026-11-20 04:00:00", "Practice 3": "2026-11-21 00:30:00",
                                   "Qualifying": "2026-11-21 04:00:00", "Race": "2026-11-22 04:00:00"}},
        {"round": 22, "sessions": {"Practice 1": "2026-11-27 13:30:00", "Race": "2026-11-29 16:00:00"}},
    ]}
    (tmp_path / "season.json").write_text(json.dumps(season))
    if done is not None:
        (tmp_path / "updates.json").write_text(json.dumps({"20": ["Race"], **done}))  # R20: an old weekend whose race is in
    monkeypatch.setattr(auto_update, "OUT", tmp_path)
    monkeypatch.setattr(auto_update, "STATE", tmp_path / "updates.json")


def test_practice_is_due_once_openf1_has_had_time(tmp_path, monkeypatch):
    _season(tmp_path, monkeypatch, {"21": ["Practice 1", "Practice 2"]})
    assert auto_update.due(datetime(2026, 11, 21, 1, 0)) == []  # FP3 still running
    assert auto_update.due(datetime(2026, 11, 21, 2, 30)) == [(21, "Practice 3")]
    assert auto_update.due(datetime(2026, 11, 21, 6, 0)) == [(21, "Practice 3"), (21, "Qualifying")]


def test_grid_refresh_before_the_race_but_never_close_to_the_start(tmp_path, monkeypatch):
    _season(tmp_path, monkeypatch, {"21": ["Practice 1", "Practice 2", "Practice 3", "Qualifying"]})
    assert auto_update.due(datetime(2026, 11, 22, 1, 30)) == [(21, "Grid")]
    assert auto_update.due(datetime(2026, 11, 22, 3, 40)) == []  # 20 min to the start: no redeploy
    assert auto_update.due(datetime(2026, 11, 22, 7, 30)) == [(21, "Race")]


def test_old_weekends_and_finished_steps_are_left_alone(tmp_path, monkeypatch):
    _season(tmp_path, monkeypatch, {"21": ["Practice 1", "Practice 2", "Practice 3", "Qualifying", "Grid", "Race"]})
    assert auto_update.due(datetime(2026, 11, 24, 12, 0)) == []  # R20's race is in (its practice is weeks old), R21 is done, R22 has not run
    assert auto_update.due(datetime(2026, 11, 27, 15, 30)) == [(22, "Practice 1")]


def test_a_race_that_was_never_built_stays_due_ahead_of_later_rounds(tmp_path, monkeypatch):
    _season(tmp_path, monkeypatch, {"21": ["Practice 1", "Practice 2", "Practice 3", "Qualifying"]})
    assert auto_update.missed(datetime(2026, 11, 26, 12, 0)) == []  # 4 days after R21's race: still an ordinary retry
    assert auto_update.due(datetime(2026, 11, 26, 12, 0)) == [(21, "Race")]
    later = datetime(2026, 11, 27, 15, 30)  # past LOOKBACK, and R22's first practice is in
    assert auto_update.missed(later) == [21]
    assert auto_update.due(later) == [(21, "Race"), (22, "Practice 1")]
    assert auto_update.due(datetime(2027, 3, 1)) == [(21, "Race"), (22, "Practice 1"), (22, "Race")]
    assert auto_update.due(datetime(2026, 11, 27, 14, 0)) == []  # still nothing while a session is on


def test_a_missed_race_that_openf1_does_not_have_fails_the_run(tmp_path, monkeypatch, capsys):
    _season(tmp_path, monkeypatch, {"21": ["Practice 1", "Practice 2", "Practice 3", "Qualifying"]})
    monkeypatch.setattr(auto_update, "ROOT", tmp_path)
    monkeypatch.setattr(auto_update, "_session_published", lambda rnd, name: False)
    monkeypatch.setattr(auto_update, "_now", lambda: datetime(2026, 11, 26, 12, 0))
    assert auto_update.build() == 0  # an upload can be days late: wait for the next run
    monkeypatch.setattr(auto_update, "_now", lambda: datetime(2026, 11, 28, 12, 0))
    assert auto_update.build() == 1
    assert "::error::R21: Race still not on OpenF1" in capsys.readouterr().out


def test_the_due_command_warns_on_stderr_and_keeps_stdout_for_the_workflow(tmp_path, monkeypatch, capsys):
    _season(tmp_path, monkeypatch, {"21": ["Practice 1", "Practice 2", "Practice 3", "Qualifying"]})
    monkeypatch.setattr(auto_update, "_now", lambda: datetime(2026, 11, 28, 12, 0))
    assert auto_update.main(["auto_update", "due"]) == 0
    out, err = capsys.readouterr()
    assert out == "R21:Race R22:Practice_1\n" and err.startswith("::warning::R21 was never built")


def test_nothing_is_published_while_a_session_is_on(tmp_path, monkeypatch):
    _season(tmp_path, monkeypatch, {"21": ["Practice 1", "Practice 2", "Practice 3"]})
    # qualifying ended long ago in this test's eyes, but the race is running: a deploy would drop the live feed
    for t in (datetime(2026, 11, 22, 3, 35), datetime(2026, 11, 22, 4, 30), datetime(2026, 11, 22, 6, 55)):
        assert auto_update.due(t) == [], t
    assert auto_update.due(datetime(2026, 11, 22, 7, 20)) == [(21, "Qualifying"), (21, "Race")]
    _season(tmp_path, monkeypatch, {"21": ["Practice 1"]})
    assert auto_update.due(datetime(2026, 11, 20, 4, 30)) == []  # FP2 is on
    assert auto_update.due(datetime(2026, 11, 20, 5, 45)) == [(21, "Practice 2")]
