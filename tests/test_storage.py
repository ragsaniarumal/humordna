from humordna.storage import append_feedback, read_feedback

def test_feedback_round_trip(tmp_path):
    path = tmp_path / "feedback.csv"
    append_feedback(path, "a", "b", "a")
    rows = read_feedback(path)
    assert len(rows) == 1
    assert rows[0]["meme_a"] == "a"
    assert rows[0]["preferred"] == "a"
