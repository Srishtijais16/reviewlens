"""Run real HTTP upload/review checks in an isolated database with prepared assets."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler
from uuid import uuid4
from vision import sample

def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    client=build_opener(ProxyHandler({}))
    def fetch(path,data=None,headers=None):
        with client.open(Request(url+path,data=data,headers=headers or {}),timeout=15) as resp:
            return resp.read()
    def upload(a,b):
        boundary=uuid4().hex
        body=b""
        for side,data in [("reference",a),("photo",b)]:
            body+=(f'--{boundary}\r\nContent-Disposition: form-data; name="{side}"; filename="sample.png"\r\nContent-Type: image/png\r\n\r\n').encode()+data+b"\r\n"
        return json.loads(fetch("/api/compare",body+f"--{boundary}--\r\n".encode(),
                                {"Content-Type":"multipart/form-data; boundary="+boundary}))
    with tempfile.TemporaryDirectory() as folder:
        server=subprocess.Popen([sys.executable,"-m","uvicorn","app:app","--port",str(port)],
                                env={**os.environ,"REVIEWLENS_DB":str(Path(folder)/"test.sqlite3")})
        try:
            for _ in range(100):
                if server.poll() is not None:raise RuntimeError("Startup failed")
                try:
                    fetch("/api/settings");break
                except URLError:time.sleep(.1)
            identical=upload(sample(19,0),sample(19,0))
            assert identical["suggested"]=="Likely match" and identical["score"]>.99
            row=upload(sample(19,0),sample(19,6))
            assert row["suggested"]=="Needs review"
            path=f"/api/reviews/{row['id']}"
            fetch(path+"/decision",b'{"verdict":"Confirmed match"}',{"Content-Type":"application/json"})
            assert json.loads(fetch(path))["decision"]=="Confirmed match"
            assert json.loads(fetch("/api/history"))[0]["id"]==row["id"]
            assert fetch("/paper").startswith(b"%PDF")
            try:upload(b"invalid",sample(1,0))
            except HTTPError as exc:assert exc.code==422
            else:raise AssertionError("Accepted invalid image")
            print("PASS upload, model inference, saved decision, history, PDF and invalid image")
        finally:
            server.terminate()
            server.wait(timeout=10)
if __name__=="__main__":main()
