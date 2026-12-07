import csv

from flappy_dda.analysis import decision_table, load_windows, move_of


def write_eps(path, rows):
    with open(path / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "global_step", "difficulty", "pipes_cleared", "steps",
                                          "ctrl_reward"])
        w.writeheader()
        step = 0
        for i, (lvl, pipes) in enumerate(rows):
            step += 100
            w.writerow({"episode": i, "global_step": step, "difficulty": lvl, "pipes_cleared": pipes, "steps": 100,
                        "ctrl_reward": ""})


def test_windows_buckets_trend_and_next_level(tmp_path):
    # window = 2: [easy 10,12] above -> medium; [medium 1,1] below -> medium; [medium 5,5] inside, trend up
    write_eps(tmp_path, [("easy", 10), ("easy", 12), ("medium", 1), ("medium", 1), ("medium", 5), ("medium", 5)])
    ws = load_windows(tmp_path, window=2, low=2, high=8)
    assert [(w.level, w.perf, w.trend, w.next_level) for w in ws] == [
        ("easy", "above", "flat", "medium"), ("medium", "below", "flat", "medium"),
        ("medium", "inside", "up", None)]
    assert ws[0].start == 0 and ws[0].end == 200 and ws[0].mean == 11


def test_decision_table_moves(tmp_path):
    write_eps(tmp_path, [("easy", 10), ("easy", 12), ("medium", 1), ("medium", 1), ("easy", 0), ("easy", 0)])
    t = decision_table(load_windows(tmp_path, window=2, low=2, high=8))
    assert t.move.tolist() == ["harder", "easier"]
    assert move_of("hard", "hard") == "stay"
