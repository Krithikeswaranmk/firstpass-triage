"""Ask a running demo about its own examples and print what it says. Standard library only."""
import json
import sys
import time
import urllib.error
import urllib.request

base = sys.argv[1].rstrip("/")
if not base.startswith(("http://127.0.0.1", "https://")):
    raise SystemExit("The address must start with https://")


def call(path: str, body: dict | None = None):
    req = urllib.request.Request(base + path, json.dumps(body).encode() if body else None,
                                 {"content-type": "application/json", "user-agent": "firstpass-check"})
    return json.loads(urllib.request.urlopen(req, timeout=180).read())


for _ in range(40):  # a sleeping free host takes about a minute to wake
    try:
        call("/healthz")
        break
    except (urllib.error.URLError, ValueError, OSError):
        time.sleep(5)
else:
    raise SystemExit("The demo did not answer.")
bad = 0
for e in call("/api/examples"):
    start = time.time()
    try:
        d = call("/api/triage", {"url": e["url"]})
    except urllib.error.HTTPError as err:
        bad += 1
        print(e["url"], "FAILED", err.code, err.read().decode()[:400])
        continue
    print(f"\n{e['url']} {e['title']}\n  {d['decision']} {d['duplicate_of'] or ''} in {time.time() - start:.1f}s. {d['why']}")
    print(f"  reply: {d['reply']}\n  model: {d['usage']}\n  warnings: {d['warnings']}")
print("results page tables:", len(call("/api/results")))
sys.exit(1 if bad else 0)
