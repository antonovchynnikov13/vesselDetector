import os, re, datetime as dt
from pathlib import Path

DATA_DIR = Path("data/karlskrona")
pattern = re.compile(r"8_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})\.wav")
cest = dt.timezone(dt.timedelta(hours=2))

usv_start = dt.datetime(2026, 5, 7, 15, 18, 6, tzinfo=cest)
usv_end   = dt.datetime(2026, 5, 7, 15, 29, 6, tzinfo=cest)
clip_dur  = dt.timedelta(seconds=21)

usv_a_clips = []
for f in sorted(DATA_DIR.glob("*.wav")):
    m = pattern.search(f.name)
    if not m: continue
    cs = dt.datetime.strptime(m.group(1), "%Y-%m-%d-%H-%M-%S").replace(tzinfo=cest)
    ce = cs + clip_dur
    if cs <= usv_end and ce >= usv_start:
        usv_a_clips.append(f.name)
        print(f"USV_A: {f.name}")

print(f"\nВсього кліпів USV_A: {len(usv_a_clips)}")