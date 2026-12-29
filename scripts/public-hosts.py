"""Fail if the conf packaged into a trial version needs a private network:
every model of every set must be served from a public address."""
import ipaddress
import json
import socket
import sys
from urllib.parse import urlparse

from glide_brain import config

PRIVATE = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")]
bad, seen = [], set()
for name in config.load()["sets"]:
    config.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CONFIG_PATH.write_text(json.dumps({"models": name}))
    cfg = config.load()
    urls = {role: (cfg[role]["base_url"], cfg[role]["key"]) for role in config.ROLES}
    urls["asr"] = (cfg["asr"]["url"], cfg["asr"]["token_key"])
    if cfg["realtime"]["model"]:
        urls["realtime"] = (cfg["realtime"]["url"], cfg["realtime"]["key"])
    for role, (url, key) in urls.items():
        host = urlparse(url).hostname
        ips = {a[4][0] for a in socket.getaddrinfo(host, 443, socket.AF_INET)}
        if any(ipaddress.ip_address(ip) in net for ip in ips for net in PRIVATE):
            bad.append(f"{name}.{role}: {host} is on a private network")
        if not config.conf().get("keys", {}).get(key):
            bad.append(f"{name}.{role}: no key {key}")
        seen.add(host)
if bad:
    sys.exit("error: not for people outside:\n  " + "\n  ".join(bad))
print("public hosts only: " + ", ".join(sorted(seen)))
