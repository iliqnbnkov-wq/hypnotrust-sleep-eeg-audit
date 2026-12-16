"""Synthetic inputs only. Direct unittest execution avoids application fixtures."""
import unittest

from hypnotrust.studio.scientific_integrity import analysis_coverage, evaluation_group, fitting_membership


class ScientificIntegrity(unittest.TestCase):
    def test_separate_fit_evidence(self):
        evidence = {"training": {"synthetic": {"source": "synthetic roster", "recording_member": False,
                                              "participant_member": True}}}
        result = fitting_membership("synthetic", evidence)
        self.assertEqual(result["training"]["stratum"], "unseen_known_participant")
        self.assertEqual(result["calibration"]["stratum"], "membership_unknown")
        self.assertEqual(fitting_membership("new filename", evidence)["training"]["stratum"], "membership_unknown")

    def test_evidence_required(self):
        for recording, participant, source, expected in [
            (True, True, "synthetic", "fitted_recording"), (False, False, "synthetic", "independent_participant"),
            (False, False, None, "membership_unknown"), (True, False, "synthetic", "membership_unknown")]:
            item = {"recording_member": recording, "participant_member": participant, "source": source}
            with self.subTest(item=item):
                self.assertEqual(fitting_membership("x", {"calibration": {"x": item}})["calibration"]["stratum"], expected)

    def test_elapsed_union(self):
        data = {"quality": {"settings": {"start": 0, "end": 305, "channel_ids": [0, 1, 2]},
                            "result": {"measured_intervals_by_channel": {"0": [[0, 250], [200, 300]],
                                                                         "1": [[0, 100], [200, 300]]}}},
                "staging": {"result": {"epochs": [{"start": 0}, {"start": 0}]}},
                "spectral": {"settings": {"start": 0, "end": 28800}}}
        summary = analysis_coverage(data, {"duration": 28800})
        self.assertEqual(summary["by_method_seconds"], {"staging": 30, "quality": 300, "spectral": 0})
        self.assertEqual(summary["analyzed_seconds"], 300)
        self.assertAlmostEqual(summary["coverage_percent"], 1.04, places=2)
        rows = {r["channel"]: r for r in summary["details"] if r["kind"] == "quality"}
        self.assertEqual(rows["1"]["analyzed_seconds"], 200)
        self.assertEqual(rows["0"]["requested"], [0, 305])
        self.assertEqual(rows["0"]["status"], "partial")
        self.assertEqual(rows["2"]["status"], "unavailable")

    def test_interactive_spectral_sample_support(self):
        entry = {"settings": {"start": 0, "end": 300},
                 "result": {"channels": [{"channel": 0, "start": 0.1, "end": 299.9},
                                         {"channel": 1, "start": 0, "end": 120}]}}
        result = analysis_coverage({"spectral": entry}, {"duration": 28800})
        channels = {row["channel"]: row for row in result["details"] if row["kind"] == "spectral"}
        self.assertEqual(channels["0"]["measured"], [[0.1, 299.9]])
        self.assertEqual(channels["1"]["requested"], [0, 300])
        self.assertAlmostEqual(result["analyzed_seconds"], 299.9)

    def test_evaluation_groups_distinguish_calibrated_overlap(self):
        evidence = {"training": {"x": {"source": "synthetic roster", "participant_member": False}},
                    "calibration": {"x": {"source": "synthetic roster", "recording_member": True}}}
        membership = fitting_membership("x", evidence)
        for view in ("v2", "v3"):
            self.assertEqual(evaluation_group(membership, view), ("independent_participant", "calibration_unused"))
        self.assertEqual(evaluation_group(membership, "v3b"), ("independent_participant", "fitted_recording"))
        self.assertEqual(evaluation_group(fitting_membership("other", evidence), "v3b"),
                         ("membership_unknown", "membership_unknown"))

    def test_clipping_and_pending(self):
        data = {"staging": {"result": {"epochs": [{"start": -10}, {"start": 20}]}}}
        rows = analysis_coverage(data, {"duration": 40})["details"]
        self.assertEqual([row["status"] for row in rows], ["pending", "pending", "complete"])
        self.assertEqual(rows[-1]["measured"], [[0, 40]])


if __name__ == "__main__":
    unittest.main()
