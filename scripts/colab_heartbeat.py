"""Runs inside the Colab kernel while a detached batch trains.

Keeps the kernel busy (Colab reclaims runtimes whose kernel looks idle) and
prints a short progress line every few minutes, until the batch log says it
has finished. Run with: ``colab exec -s <session> -f scripts/colab_heartbeat.py --timeout 0``
"""

import json
import os
import time

LOG = "/content/runs/batch.log"
STATUS = "/content/runs/batch_status.jsonl"
EVERY_S = 300

while True:
    done = []
    if os.path.exists(STATUS):
        with open(STATUS) as fh:
            done = [json.loads(line) for line in fh if line.strip()]
    finished = False
    if os.path.exists(LOG):
        with open(LOG, errors="replace") as fh:
            finished = "BATCH DONE" in fh.read()
    last = done[-1] if done else {}
    print(
        time.strftime("%H:%M:%S"),
        f"runs finished: {len(done)}",
        f"last: {last.get('run_id', '-')} {last.get('status', '')} {last.get('minutes', '')}m",
        flush=True,
    )
    if finished:
        print("BATCH DONE", flush=True)
        break
    time.sleep(EVERY_S)
