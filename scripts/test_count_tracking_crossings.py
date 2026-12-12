"""Behavior checks for line counting using controlled bottom-center trajectories."""
import unittest

from count_tracking_crossings import crossings


class LineCountingTest(unittest.TestCase):
    def count(self, points):
        rows = (
            {"frame_idx": frame, "detections": [
                {"assigned": assigned, "track_id": track_id, "class": category, "xyxy": [x - 2, y - 8, x + 2, y]}
            ]}
            for frame, x, y, track_id, category, assigned in points
        )
        return list(crossings(rows, [0, 0, 100, 0], margin=3, max_gap=10))

    def trajectory(self, *samples):
        return self.count((frame, x, y, 1, "person", True) for frame, x, y in samples)

    def test_jitter_then_crossing(self):
        events = self.trajectory((0, 25, -10), (1, 25, 1), (2, 25, -1), (3, 25, 10))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["direction"], "negative_to_positive")
        self.assertEqual((events[0]["frame"], events[0]["x"], events[0]["y"]), (1.5, 25.0, 0.0))

    def test_turnaround_after_crossing_counts_both_directions(self):
        events = self.trajectory((0, 25, -10), (1, 25, 10), (2, 25, -10))
        self.assertEqual([row["direction"] for row in events], ["negative_to_positive", "positive_to_negative"])

    def test_turnaround_before_crossing_does_not_count(self):
        self.assertEqual(self.trajectory((0, 25, -10), (1, 25, 1), (2, 25, -10)), [])

    def test_line_segment_excludes_crossing_beyond_endpoint(self):
        self.assertEqual(self.trajectory((0, 101, -10), (1, 101, 10)), [])

    def test_short_gap_recovers_but_long_gap_does_not(self):
        self.assertEqual(len(self.trajectory((0, 25, -10), (10, 25, 10))), 1)
        self.assertEqual(self.trajectory((0, 25, -10), (11, 25, 10)), [])

    def test_unassigned_box_cannot_create_or_bridge_crossing(self):
        self.assertEqual(self.count([(0, 25, -10, 1, "person", True),
                                     (1, 25, 10, 1, "person", False)]), [])

    def test_class_namespace_and_id_changes_do_not_bridge(self):
        self.assertEqual(self.count([(0, 25, -10, 1, "person", True),
                                     (1, 25, 10, 1, "motorcycle", True),
                                     (2, 25, 10, 2, "person", True)]), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
