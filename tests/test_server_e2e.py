"""Multi-process restart E2E test for FastAPI + LangGraph SqliteSaver + ReviewStore."""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import httpx

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(base_url: str, timeout_s: float = 15.0) -> None:
    deadline = time.time() + timeout_s
    with httpx.Client(trust_env=False, timeout=2.0) as client:
        while time.time() < deadline:
            try:
                r = client.get(f"{base_url}/api/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.25)
    raise TimeoutError(f"Server did not become healthy at {base_url}")


class TestServerRestartE2E(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="crag_e2e_"))
        self.procs: list[subprocess.Popen] = []

    def tearDown(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=3)
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _start_server(self, port: int) -> subprocess.Popen:
        env = os.environ.copy()
        env["CRAG_LLM_MODE"] = "mock"
        env["CRAG_DB_DIR"] = str(self.tmp_dir)
        env["NO_PROXY"] = "127.0.0.1,localhost"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=str(PROJECT_DIR),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.procs.append(proc)
        _wait_health(f"http://127.0.0.1:{port}")
        return proc

    def _stop_server(self, proc: subprocess.Popen) -> None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)

    def test_hitl_persists_across_server_restart_and_enforces_409(self) -> None:
        port1 = _free_port()
        url1 = f"http://127.0.0.1:{port1}"
        proc1 = self._start_server(port1)

        with httpx.Client(trust_env=False, timeout=10.0) as client:
            # 1. Normal query completes immediately
            r_norm = client.post(
                f"{url1}/api/chat",
                json={"query": "พนักงานอายุงาน 2 ปี ได้วันลาพักร้อนกี่วัน", "thread_id": "e2e-norm"},
            )
            self.assertEqual(r_norm.status_code, 200)
            self.assertEqual(r_norm.json()["status"], "completed")

            # 2. High-risk query pauses for HR/Legal review
            r_hr = client.post(
                f"{url1}/api/chat",
                json={
                    "query": "เลิกจ้างพนักงานอายุงาน 4 ปี ต้องจ่ายค่าชดเชยกี่วัน",
                    "thread_id": "e2e-hitl",
                },
            )
            self.assertEqual(r_hr.status_code, 200)
            data_hr = r_hr.json()
            self.assertEqual(data_hr["status"], "waiting_review")
            review_id = data_hr["review_id"]

        # 3. Kill server #1 and start server #2 pointing to same SQLite dir
        self._stop_server(proc1)

        port2 = _free_port()
        url2 = f"http://127.0.0.1:{port2}"
        proc2 = self._start_server(port2)

        with httpx.Client(trust_env=False, timeout=10.0) as client:
            # 4. Pending ticket must still exist after restart
            r_list = client.get(f"{url2}/api/reviews", params={"status": "pending"})
            self.assertEqual(r_list.status_code, 200)
            reviews = r_list.json()["reviews"]
            self.assertEqual(len(reviews), 1)
            self.assertEqual(reviews[0]["review_id"], review_id)

            # 5. Approve and resume LangGraph thread
            r_dec = client.post(
                f"{url2}/api/reviews/{review_id}/decision",
                json={"decision": "approved", "reviewer_note": "Approved after HR & Legal check"},
            )
            self.assertEqual(r_dec.status_code, 200)
            self.assertEqual(r_dec.json()["status"], "completed")

            # 6. Thread state must now be completed
            r_thr = client.get(f"{url2}/api/threads/e2e-hitl")
            self.assertEqual(r_thr.status_code, 200)
            self.assertEqual(r_thr.json()["status"], "completed")

            # 7. Duplicate decision must return 409 Conflict
            r_dup = client.post(
                f"{url2}/api/reviews/{review_id}/decision",
                json={"decision": "rejected"},
            )
            self.assertEqual(r_dup.status_code, 409)

        self._stop_server(proc2)


if __name__ == "__main__":
    unittest.main()
