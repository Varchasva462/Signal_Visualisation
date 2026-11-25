import os
import tempfile
import unittest
import pandas as pd

from csv_mapper import ROW_INDEX_SENTINEL, build_standardized_dataframe, inspect_csv


class TestCSVMapper(unittest.TestCase):
    def test_standard_csv_needs_no_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "std.csv")
            pd.DataFrame({"Timestamp": [0.0, 0.5, 1.0], "SensorValue": [1.0, 2.0, 3.0]}).to_csv(
                path, index=False
            )
            info = inspect_csv(path)
            self.assertFalse(info["needs_mapping"])
            self.assertEqual(info["suggested_time"], "Timestamp")
            self.assertEqual(info["suggested_value"], "SensorValue")

    def test_arbitrary_columns_and_iso_datetime(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sensor.csv")
            pd.DataFrame(
                {
                    "recorded_at": [
                        "2026-01-01T00:00:00Z",
                        "2026-01-01T00:00:01Z",
                        "2026-01-01T00:00:02.5Z",
                    ],
                    "device_name": ["imu-1", "imu-1", "imu-1"],
                    "temp_c": [25.1, 25.4, 26.0],
                }
            ).to_csv(path, index=False)

            info = inspect_csv(path)
            self.assertTrue(info["needs_mapping"])
            self.assertEqual(info["suggested_time"], "recorded_at")
            self.assertEqual(info["suggested_value"], "temp_c")

            clean_df, map_meta = build_standardized_dataframe(
                info["raw_df"], info["suggested_time"], info["suggested_value"]
            )
            self.assertEqual(list(clean_df.columns), ["Timestamp", "SensorValue"])
            self.assertEqual(map_meta["time_mode"], "datetime_elapsed_sec")
            self.assertAlmostEqual(clean_df["Timestamp"].iloc[0], 0.0)
            self.assertAlmostEqual(clean_df["Timestamp"].iloc[-1], 2.5)

    def test_single_column_falls_back_to_row_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "single.csv")
            pd.DataFrame({"voltage": [3.3, 3.28, 3.25]}).to_csv(path, index=False)
            info = inspect_csv(path)
            self.assertEqual(info["suggested_time"], ROW_INDEX_SENTINEL)
            self.assertEqual(info["suggested_value"], "voltage")
            clean_df, map_meta = build_standardized_dataframe(
                info["raw_df"], info["suggested_time"], info["suggested_value"]
            )
            self.assertEqual(map_meta["time_mode"], "row_index")
            self.assertEqual(list(clean_df["Timestamp"]), [0.0, 1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
