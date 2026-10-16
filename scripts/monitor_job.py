import subprocess
import time
import sys

job_slug = "viraj24092005/niftyvol-job"
print(f"Monitoring execution of {job_slug}...", flush=True)

while True:
    res = subprocess.run(
        [r"d:\VIRAJ\VJTI\FYP\viraj\Scripts\kaggle.exe", "kernels", "status", job_slug],
        capture_output=True,
        text=True
    )
    st = res.stdout.strip()
    print(f"[{time.strftime('%H:%M:%S')}] {st}", flush=True)
    if "complete" in st.lower() or "KernelWorkerStatus.COMPLETE" in st:
        print("Kernel execution COMPLETED successfully!", flush=True)
        break
    if "error" in st.lower() or "failed" in st.lower() or "cancel" in st.lower():
        print(f"Kernel execution reached terminal state: {st}", flush=True)
        # Fetch logs
        log_res = subprocess.run(
            [r"d:\VIRAJ\VJTI\FYP\viraj\Scripts\kaggle.exe", "kernels", "logs", job_slug],
            capture_output=True,
            text=True
        )
        print("=== KERNEL LOGS ===")
        print(log_res.stdout[-3000:])
        sys.exit(1)
    time.sleep(30)
