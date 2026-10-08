"""Print the stdout/stderr of a fetched Kaggle job log."""
import json
import sys
from pathlib import Path

slug = sys.argv[1]
tail = int(sys.argv[2]) if len(sys.argv) > 2 else 0
lines = []
for f in Path("kaggle/_outputs", slug).glob("*.log"):
    for line in f.read_text().splitlines():
        line = line.strip().lstrip("[,").rstrip("]")
        try:
            lines.append(json.loads(line)["data"])
        except Exception:
            pass
text = "".join(lines).splitlines()
print("\n".join(text[-tail:] if tail else text))
