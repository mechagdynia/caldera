"""POST /v1/cache/clear: RAM and disk conversation-cache clearing, auth, origin, status codes, and routing."""
from __future__ import annotations

import http.client
import json
import threading
import unittest
from pathlib import Path

from serve.engine.errors import EngineDied
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class CacheEngine(ProcessEngine):
    """In-process fake ProcessEngine recording clear_cache calls and simulating RAM/disk tiers."""

    takes_text = False

    def __init__(self, tok, *, name="M", ram=(2, 128 << 20), disk=(5, 512 << 20), up=True):
        self.name = name
        self.reply = MockEngine(tok, "Hello.", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.asleep, self.unloaded, self.progress, self.restore_s = False, not up, None, 0.0
        self.up, self.batch = up, 0
        self.ram = list(ram)
        self.disk = list(disk)
        self.calls: list[str] = []
        self.fail_died = False

    def alive(self):
        return self.up

    def clear_cache(self, tier: str = "all", timeout: float = 60.0) -> dict:
        if self.fail_died:
            raise EngineDied("the engine ended")
        self.calls.append(tier)
        r_ent, r_b = (self.ram[0], self.ram[1]) if tier in ("all", "ram") else (0, 0)
        d_fil, d_b = (self.disk[0], self.disk[1]) if tier in ("all", "disk") else (0, 0)
        if tier in ("all", "ram"):
            self.ram = [0, 0]
        if tier in ("all", "disk"):
            self.disk = [0, 0]
        return {"ram": {"entries": r_ent, "bytes": r_b}, "disk": {"files": d_fil, "bytes": d_b}}

    def generate(self, *args, **kwargs):
        yield from self.reply.generate(*args, **kwargs)


class CacheClearTests(unittest.TestCase):
    def _start(self, target):
        httpd = serve(target, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd.server_address[1]

    def _req(self, port, method, path, body=b"{}", headers=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            hdrs = {"Content-Type": "application/json"}
            if headers:
                hdrs.update(headers)
            c.request(method, path, body=body, headers=hdrs)
            r = c.getresponse()
            raw = r.read().decode()
            return r.status, json.loads(raw) if raw else None, dict(r.getheaders())
        finally:
            c.close()

    def test_clear_all_ram_disk_and_idempotent_empty(self):
        tok = ByteTokenizer()
        eng = CacheEngine(tok, ram=(2, 1000), disk=(3, 5000))
        svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), model_name="M")
        port = self._start(svc)

        # Empty body defaults to tier="all"
        code, body, _ = self._req(port, "POST", "/v1/cache/clear", body=b"")
        self.assertEqual(code, 200)
        self.assertEqual(body, {
            "status": "cleared",
            "tier": "all",
            "ram": {"entries": 2, "bytes": 1000},
            "disk": {"files": 3, "bytes": 5000},
        })
        self.assertEqual(eng.calls, ["all"])

        # Idempotent on empty cache
        code, body, _ = self._req(port, "POST", "/v1/cache/clear", body=b"{}")
        self.assertEqual(code, 200)
        self.assertEqual(body["ram"], {"entries": 0, "bytes": 0})
        self.assertEqual(body["disk"], {"files": 0, "bytes": 0})

        # Separate ram and disk tiers
        eng.ram, eng.disk = [1, 256], [4, 4096]
        code, body, _ = self._req(port, "POST", "/v1/cache/clear", body=json.dumps({"tier": "ram"}).encode())
        self.assertEqual(code, 200)
        self.assertEqual(body["tier"], "ram")
        self.assertEqual(body["ram"], {"entries": 1, "bytes": 256})
        self.assertEqual(body["disk"], {"files": 0, "bytes": 0})
        self.assertEqual(eng.disk, [4, 4096])

        code, body, _ = self._req(port, "POST", "/v1/cache/clear", body=json.dumps({"tier": "disk"}).encode())
        self.assertEqual(code, 200)
        self.assertEqual(body["tier"], "disk")
        self.assertEqual(body["ram"], {"entries": 0, "bytes": 0})
        self.assertEqual(body["disk"], {"files": 4, "bytes": 4096})

    def test_validation_400_and_method_405(self):
        tok = ByteTokenizer()
        eng = CacheEngine(tok)
        svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), model_name="M")
        port = self._start(svc)

        code, _, hdrs = self._req(port, "GET", "/v1/cache/clear", body=None)
        self.assertEqual(code, 405)
        self.assertEqual(hdrs.get("Allow"), "POST")

        code, _, _ = self._req(port, "POST", "/v1/cache/clear", body=b"{bad json")
        self.assertEqual(code, 400)

        code, _, _ = self._req(port, "POST", "/v1/cache/clear", body=json.dumps({"tier": "vram"}).encode())
        self.assertEqual(code, 400)

        code, _, _ = self._req(port, "POST", "/v1/cache/clear", body=json.dumps({"extra": 1}).encode())
        self.assertEqual(code, 400)
        self.assertEqual(eng.calls, [])

    def test_auth_401_and_foreign_origin_403(self):
        tok = ByteTokenizer()
        eng = CacheEngine(tok)
        svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), model_name="M")
        svc.api_key = "secret-key"
        port = self._start(svc)

        # Missing key -> 401
        code, _, _ = self._req(port, "POST", "/v1/cache/clear", body=b"{}")
        self.assertEqual(code, 401)

        # Wrong key -> 401
        code, _, _ = self._req(port, "POST", "/v1/cache/clear", body=b"{}",
                               headers={"Authorization": "Bearer wrong"})
        self.assertEqual(code, 401)

        # Valid key + foreign Origin -> 403
        code, _, _ = self._req(port, "POST", "/v1/cache/clear", body=b"{}",
                               headers={"Authorization": "Bearer secret-key", "Origin": "https://evil.example"})
        self.assertEqual(code, 403)

        # Valid key -> 200
        code, body, _ = self._req(port, "POST", "/v1/cache/clear", body=b"{}",
                                  headers={"Authorization": "Bearer secret-key"})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "cleared")

    def test_busy_409_and_asleep_not_loaded_died_503(self):
        tok = ByteTokenizer()
        eng = CacheEngine(tok)
        svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), model_name="M")
        port = self._start(svc)

        # Busy (fifo held by active request) -> 409
        svc.fifo.acquire()
        try:
            code, body, _ = self._req(port, "POST", "/v1/cache/clear", body=b"{}")
            self.assertEqual(code, 409)
            self.assertEqual(body["status"], "busy")
        finally:
            svc.fifo.release()

        # Asleep -> 503
        eng.asleep = True
        code, body, _ = self._req(port, "POST", "/v1/cache/clear", body=b"{}")
        self.assertEqual(code, 503)
        self.assertEqual(body["status"], "asleep")
        eng.asleep = False

        # Not loaded -> 503
        eng.up = False
        code, body, _ = self._req(port, "POST", "/v1/cache/clear", body=b"{}")
        self.assertEqual(code, 503)
        self.assertEqual(body["status"], "not loaded")
        eng.up = True

        # Engine died mid-command -> 503
        eng.fail_died = True
        code, _, _ = self._req(port, "POST", "/v1/cache/clear", body=b"{}")
        self.assertEqual(code, 503)

    def test_multi_model_routing_and_unknown_model_404(self):
        tok = ByteTokenizer()
        eng_a = CacheEngine(tok, name="A", ram=(1, 100), disk=(1, 200), up=True)
        eng_b = CacheEngine(tok, name="B", ram=(2, 300), disk=(2, 400), up=False)
        svc_a = Service(eng_a, tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
        svc_b = Service(eng_b, tok, ChatTemplate.from_file(TEMPLATE), model_name="B")
        router = Router([svc_a, svc_b])
        router.current = svc_a
        self.addCleanup(router.stop)
        port = self._start(router)

        # Unknown model -> 404
        code, _, _ = self._req(port, "POST", "/v1/cache/clear", body=json.dumps({"model": "NOPE"}).encode())
        self.assertEqual(code, 404)

        # Unloaded model B -> 503 not loaded
        code, body, _ = self._req(port, "POST", "/v1/cache/clear", body=json.dumps({"model": "B"}).encode())
        self.assertEqual(code, 503)
        self.assertEqual(body["status"], "not loaded")

        # Loaded model A -> 200
        code, body, _ = self._req(port, "POST", "/v1/cache/clear", body=json.dumps({"model": "A"}).encode())
        self.assertEqual(code, 200)
        self.assertEqual(body["ram"], {"entries": 1, "bytes": 100})
        self.assertEqual(body["disk"], {"files": 1, "bytes": 200})


if __name__ == "__main__":
    unittest.main()
