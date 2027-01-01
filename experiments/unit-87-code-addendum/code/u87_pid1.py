# The first process of every Unit 87 pod, sent as its entrypoint (python3 -c <this text> <end> <exit>). It reaps
# finished processes, asks RunPod to terminate its own pod with the pod-scoped key RunPod sets in every pod once <end>
# seconds have passed, and exits at <exit> seconds whatever happens. Standard library only; not yet run (Gate Zero).
import os
import signal
import sys
import time
import urllib.request

signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
end_at, exit_at = int(sys.argv[1]), int(sys.argv[2])
t0, asked = time.monotonic(), False


def reap():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


while True:
    reap()
    t = time.monotonic() - t0
    if not asked and t >= end_at:
        asked = True
        try:
            r = urllib.request.Request('https://api.runpod.io/v2/pods/' + os.environ['RUNPOD_POD_ID'],
                                       method='DELETE',
                                       headers={'Authorization': 'Bearer ' + os.environ['RUNPOD_API_KEY']})
            urllib.request.urlopen(r, timeout=30).close()
        except Exception:
            pass
    if t >= exit_at:
        sys.exit(0)
    time.sleep(2)
