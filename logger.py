import csv
import json
import os
from collections import defaultdict

class Logger:
    def __init__(self):
        self.logs = defaultdict(list)

    def log(self, key, value):
        """Log a value under a specific key (column)."""
        self.logs[key].append(value)

    def log_dict(self, data_dict):
        """Log multiple values from a dictionary."""
        for key, value in data_dict.items():
            self.log(key, value)

    def save_csv(self, filepath):
        """Save all logged data to a CSV file."""
        keys = self.logs.keys()
        num_rows = max(len(v) for v in self.logs.values())

        # Pad short lists
        for key in keys:
            while len(self.logs[key]) < num_rows:
                self.logs[key].append("")

        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for i in range(num_rows):
                row = {key: self.logs[key][i] for key in keys}
                writer.writerow(row)
        print(f"[Logger] Saved CSV to '{filepath}'")

    def save_json(self, filepath):
        """Save all logged data to a JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.logs, f, indent=2)
        print(f"[Logger] Saved JSON to '{filepath}'")

    def get_data(self):
        """Return the logs as a list of dicts (row-wise)."""
        keys = list(self.logs.keys())
        num_rows = max(len(v) for v in self.logs.values())
        rows = []
        for i in range(num_rows):
            row = {}
            for key in keys:
                row[key] = self.logs[key][i] if i < len(self.logs[key]) else None
            rows.append(row)
        return rows