"""把 data/tips.csv 嵌入 web/index.html，生成无需服务器的单文件网页。"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "index.html"
CSV = ROOT / "data" / "tips.csv"

rows = []
with CSV.open(encoding="utf-8", newline="") as fh:
    for row in csv.DictReader(fh):
        rows.append({
            "total_bill": float(row["total_bill"]),
            "tip": float(row["tip"]),
            "size": int(row["size"]),
        })

html = PAGE.read_text(encoding="utf-8")
start = html.index("const DATA = ") + len("const DATA = ")
end = html.index(";", start)
html = html[:start] + json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + html[end:]
PAGE.write_text(html, encoding="utf-8")
print(f"已嵌入 {len(rows)} 条记录到 {PAGE}")
