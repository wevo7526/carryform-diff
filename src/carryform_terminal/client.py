from http.client import HTTPConnection, HTTPException
import json
import re

from .output import say


class Companion:
    """Optional local-only client. Never use system proxies, redirects or stored credentials."""
    def __init__(self, code):
        if not re.fullmatch(r"[A-Za-z0-9_-]{24}",code):
            raise ValueError("Copy a fresh Companion code.")
        self.token = ""
        self.session = code
        self.session = self.call("pair", {})["session"]
        self.status()

    def call(self, path, body=None):
        conn = HTTPConnection("127.0.0.1", 3479, timeout=30)
        try:
            headers = {"X-Carryform-Client":"terminal", "X-Session":self.session,
                       "Content-Type":"application/json","X-Carryform":self.token}
            conn.request("GET" if body is None else "POST", "/_carryform/"+path,
                         None if body is None else json.dumps(body), headers)
            response = conn.getresponse()
            if response.status == 403:
                raise ValueError("Pairing expired or revoked. Use /connect with a new code.")
            data = json.loads(response.read(8*1024*1024))
            if response.status != 200:
                raise ValueError(data.get("error","Companion unavailable."))
            return data
        finally:
            conn.close()

    def status(self):
        state = self.call("work")
        self.token = state["token"]
        return state

    def do(self, action, **payload):
        return self.call("work",dict(action=action,**payload))

    def watch(self, uid):
        """Show provisional text. Only /get supplies the final validated result."""
        conn = HTTPConnection("127.0.0.1", 3479, timeout=30)
        try:
            conn.request("POST","/_carryform/work",json.dumps(dict(action="stream",id=uid)),
                         {"X-Carryform-Client":"terminal","X-Session":self.session,"X-Carryform":self.token,
                          "Content-Type":"application/json","Accept":"text/event-stream"})
            stream = conn.getresponse()
            if stream.status != 200 or stream.getheader("Content-Type","").split(";")[0]!="text/event-stream":
                raise ValueError("Stream unavailable. Use /show "+uid+" before retrying.")
            while line := stream.readline(1024*1024):
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                if event.get("id")!=uid:
                    raise ValueError("Unexpected job in stream.")
                if event.get("text"):
                    say(event["text"],end="",color="90")
                if event["state"] in ("ready","failed","cancelled"):
                    say()
                    return
            raise ValueError("Stream ended. Check /history before retrying.")
        finally:
            conn.close()

    def close(self):
        try:
            self.call("disconnect",{})
        except (OSError, ValueError, HTTPException):
            pass
