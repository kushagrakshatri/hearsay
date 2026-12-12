#!/usr/bin/env python3
"""RunPod helper (sandbox side). The API key is injected on the wire by the host; never read here.
  rp.py create GPU_ID [disk_gb]   deploy an on-demand pod running pod/srv.py; state in $FT_STATE (pod.json)
  rp.py status | balance | terminate | list
  rp.py sh 'cmd'                  run a command on the pod (100 s cap)
  rp.py put LOCAL REMOTE | get REMOTE LOCAL
"""
import base64, json, os, secrets, sys, time, urllib.request
STATE = os.environ.get("FT_STATE", os.path.expanduser("~/pod.json"))
HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = os.environ.get("FT_IMAGE", "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")

def gql(q):
    r = urllib.request.Request("https://api.runpod.io/graphql", json.dumps({"query": q}).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=60))
    if d.get("errors"): raise SystemExit(json.dumps(d["errors"]))
    return d["data"]

def st(): return json.load(open(STATE))
def url(path): s = st(); return f"https://{s['id']}-7000.proxy.runpod.net{path}"
def req(method, path, data=None, timeout=110):
    r = urllib.request.Request(url(path), data=data, method=method, headers={"X-Token": st()["token"], "User-Agent": "curl/8.5"})
    return urllib.request.urlopen(r, timeout=timeout).read()

def create(gpu, disk=80):
    tok = secrets.token_hex(16)
    srv = base64.b64encode(open(os.path.join(HERE, "srv.py"), "rb").read()).decode()
    args = f"bash -c 'echo {srv} | base64 -d > /srv.py && python /srv.py'"
    q = f'''mutation {{ podFindAndDeployOnDemand(input: {{ cloudType: ALL, gpuCount: 1, gpuTypeId: "{gpu}", name: "hearsay-ft",
      imageName: "{IMAGE}", containerDiskInGb: {disk}, volumeInGb: 0, minVcpuCount: 6, minMemoryInGb: 24,
      dockerArgs: {json.dumps(args)}, ports: "7000/http", {{cuda}}
      env: [{{ key: "SRV_TOKEN", value: "{tok}" }}] }}) {{ id costPerHr machine {{ gpuDisplayName }} }} }}'''
    d = gql(q.replace('{cuda}', os.environ.get('FT_CUDA', '')))["podFindAndDeployOnDemand"]
    json.dump(dict(id=d["id"], token=tok, cost=d["costPerHr"], created=time.time()), open(STATE, "w"))
    print(json.dumps(d))

def main():
    c, a = sys.argv[1], sys.argv[2:]
    if c == "create": create(a[0], int(a[1]) if len(a) > 1 else 80)
    elif c == "balance": print(json.dumps(gql("query { myself { clientBalance currentSpendPerHr } }")["myself"]))
    elif c == "list": print(json.dumps(gql("query { myself { pods { id name desiredStatus costPerHr } networkVolumes { id } } }")["myself"]))
    elif c == "status":
        print(json.dumps(gql(f'query {{ pod(input: {{podId: "{st()["id"]}"}}) {{ id desiredStatus costPerHr runtime {{ uptimeInSeconds }} }} }}')))
    elif c == "terminate":
        pid = a[0] if a else st()["id"]
        print(gql(f'mutation {{ podTerminate(input: {{podId: "{pid}"}}) }}'))
    elif c == "sh": sys.stdout.write(req("POST", "/sh", a[0].encode()).decode(errors="replace"))
    elif c == "put": print(req("PUT", "/f?p=" + a[1], open(a[0], "rb").read(), timeout=600).decode())
    elif c == "get": open(a[1], "wb").write(req("GET", "/f?p=" + a[0], timeout=600)); print("ok", os.path.getsize(a[1]))
    elif c == "ping": print(urllib.request.urlopen(url("/ping"), timeout=20).read())

if __name__ == "__main__": main()
