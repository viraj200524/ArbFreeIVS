import subprocess
import json
import time

for i in range(40):
    time.sleep(10)
    res = subprocess.run(
        [r"d:\VIRAJ\VJTI\FYP\viraj\Scripts\kaggle.exe", "datasets", "status", "viraj24092005/niftyvol-repo", "--format", "json"],
        capture_output=True,
        text=True
    )
    try:
        data = json.loads(res.stdout)
        st = data.get("status")
        ver = data.get("current_version_number")
        print(f"[{i*10+10}s] Status: {st} | Version: {ver}", flush=True)
        if st == "ready" and ver is not None and ver >= 17:
            print("Dataset version 17 is READY!", flush=True)
            break
    except Exception as e:
        print("Error parsing output:", res.stdout, e, flush=True)
