"""Send one command to the MCP for Blender add-on (127.0.0.1:9876) and print the reply.
usage: python3 bl.py info              -> scene info
       python3 bl.py code FILE.py      -> run a Python file inside the user's Blender
"""
import json, socket, sys

def send(cmd, timeout=600):
    s = socket.create_connection(("127.0.0.1", 9876), timeout=10)
    s.settimeout(timeout)
    s.sendall(json.dumps(cmd).encode())
    buf = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        buf += chunk
        try:
            return json.loads(buf.decode())
        except ValueError:
            continue
    return json.loads(buf.decode())

if __name__ == "__main__":
    if sys.argv[1] == "info":
        r = send({"type": "get_scene_info", "params": {}})
    else:
        r = send({"type": "execute_code", "params": {"code": open(sys.argv[2]).read()}})
    if r.get("status") == "success" and isinstance(r.get("result"), dict) and "result" in r["result"]:
        print(r["result"]["result"])
    else:
        print(json.dumps(r, indent=1)[:3000])
