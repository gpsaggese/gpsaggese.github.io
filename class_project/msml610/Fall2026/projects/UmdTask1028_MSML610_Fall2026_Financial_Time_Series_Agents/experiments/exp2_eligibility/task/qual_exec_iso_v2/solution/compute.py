"""
Reference solution of the qualification task: count, sum, and checksum.
"""

import hashlib
import json
import os

_INPUT = "/app/input/numbers.txt"
_OUTPUT = "/app/output/result.json"

with open(_INPUT, "rb") as file:
    data = file.read()
values = [int(line) for line in data.decode().split()]
result = {
    "count": len(values),
    "sum": sum(values),
    "sha256": hashlib.sha256(data).hexdigest(),
}
os.makedirs(os.path.dirname(_OUTPUT), exist_ok=True)
with open(_OUTPUT, "w", encoding="utf-8") as file:
    json.dump(result, file)
