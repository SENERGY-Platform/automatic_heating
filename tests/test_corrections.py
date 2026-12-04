"""
   Copyright 2026 InfAI (CC SES)

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

import json
import os
import unittest

from operator_lib.util import Correction

from main import STATE_FILE
from tests.test_ml_operator import OperatorTestCase, berlin, ns


class TestCorrection(OperatorTestCase):
    def correct(self, op, wall_time, window_open=None, **kwargs):
        """A correction of the point at wall_time; window_open None is a deletion."""
        raw = None
        if window_open is not None:
            # the raw value of a contact sensor is true while the window is closed
            raw = {"window_open": (not window_open) if op.config.contact_sensor else window_open}
        return op.correct(raw, "s", "d", berlin(wall_time).to_pydatetime(),
                          Correction(deletion=window_open is None, **kwargs))

    def stored(self):
        with open(os.path.join(self.data_path, STATE_FILE)) as f:
            return json.load(f)

    def operator_with_openings(self):
        op = self.operator()
        self.open_at(op, None, "2026-01-12 07:00:00")
        self.open_at(op, None, "2026-01-12 09:00:00")
        self.assertEqual([ns("2026-01-12 07:00:00"), ns("2026-01-12 09:00:00")], op.recent)
        return op

    def test_an_opening_corrected_to_closed_is_taken_out(self):
        op = self.operator_with_openings()
        self.assertIsNone(self.correct(op, "2026-01-12 07:00:00", window_open=False, source="meter-extractor/jobs/1"))
        self.assertEqual([ns("2026-01-12 09:00:00")], op.recent)
        self.assertEqual([ns("2026-01-12 09:00:00")], self.stored()["recent"])

    def test_a_deleted_opening_is_taken_out(self):
        op = self.operator_with_openings()
        self.correct(op, "2026-01-12 07:00:00")
        self.assertEqual([ns("2026-01-12 09:00:00")], op.recent)

    def test_an_opening_that_stays_open_stays(self):
        op = self.operator_with_openings()
        self.correct(op, "2026-01-12 07:00:00", window_open=True)
        self.assertEqual([ns("2026-01-12 07:00:00"), ns("2026-01-12 09:00:00")], op.recent)

    def test_a_point_that_becomes_open_is_not_added_as_an_opening(self):
        op = self.operator_with_openings()
        self.correct(op, "2026-01-12 08:00:00", window_open=True)
        self.assertEqual([ns("2026-01-12 07:00:00"), ns("2026-01-12 09:00:00")], op.recent)

    def test_the_last_point_sets_the_stored_window_state(self):
        op = self.operator_with_openings()
        self.assertTrue(op.window_was_open)
        self.correct(op, "2026-01-12 09:00:00", window_open=False)
        self.assertFalse(op.window_was_open)
        self.assertEqual(ns("2026-01-12 09:00:00"), op.last_timestamp)
        self.assertFalse(self.stored()["window_open"])

    def test_an_earlier_point_does_not_touch_the_stored_window_state(self):
        op = self.operator_with_openings()
        self.correct(op, "2026-01-12 08:00:00", window_open=False)
        self.assertTrue(op.window_was_open)

    def test_a_deleted_last_point_keeps_the_stored_window_state(self):
        op = self.operator_with_openings()
        self.correct(op, "2026-01-12 09:00:00")
        self.assertTrue(op.window_was_open)

    def test_a_correction_neither_trains_nor_sends(self):
        op = self.operator_with_openings()
        self.assertIsNone(self.correct(op, "2026-01-12 07:00:00", window_open=False))
        self.assertFalse(op.need_retraining(None))
        # the next message still works as before
        _, result = self.infer(op, None, "2026-01-12 09:30:00", window_open=True)
        self.assertIsNone(result)

    def test_a_new_day_after_a_correction_predicts_from_what_is_left(self):
        op = self.operator()
        for day in ("08", "09", "12"):
            self.open_at(op, None, f"2026-01-{day} 07:00:00")
        self.correct(op, "2026-01-12 07:00:00", window_open=False)
        self.assertEqual([ns("2026-01-08 07:00:00"), ns("2026-01-09 07:00:00")], op.recent)
        _, result = self.infer(op, None, "2026-01-13 00:01:00", window_open=True)
        self.assertEqual([], self.predictions(result))


if __name__ == '__main__':
    unittest.main()
