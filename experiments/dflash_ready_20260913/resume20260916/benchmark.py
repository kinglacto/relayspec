"""Partition missing IDs without changing the pinned inference implementation."""
from pathlib import Path
import os
original=Path(__file__).resolve().parents[1]/'dflash_benchmark.py'
source=original.read_text()
source=source.replace("rows=rows[a.worker::a.workers]", "\nif a.phase=='full':\n remaining=json.loads((R/'resume20260916/inventory.json').read_text())['remaining'][a.suite]\n rows=[r for r in rows if r['group_id'] in remaining]\nrows=rows[a.worker::a.workers]")
source=source.replace("out=R/'measurements'/", "out=R/'resume20260916/measurements'/")
exec(compile(source,str(original),'exec'),{'__name__':'__main__','__file__':str(original)})
