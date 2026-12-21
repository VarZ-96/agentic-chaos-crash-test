"""Export a zero-backend static bundle of the dashboard into docs/ for Vercel or GitHub Pages."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dashboard.server import create_app  # noqa: E402


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or "default"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


STATIC_SHIM = """
<script>
window.__STATIC_RUNS__ = Object.create(null);
async function __staticApi(path, opt){
  const u = new URL(path, window.location.origin);
  const p = u.pathname, params = u.searchParams;
  const slug = (s) => String(s || "").replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "") || "default";
  if(p === "/api/project") return fetch("./data/project.json").then(r => r.json());
  if(p === "/api/sources") return fetch("./data/sources.json").then(r => r.json());
  if(p === "/api/experiment") return fetch(`./data/experiment_${slug(params.get("key"))}.json`).then(r => r.json());
  if(p === "/api/compare"){
    const k = slug(params.get("key")), m = slug(params.get("model")), sc = slug(params.get("scope") || "broken");
    return fetch(`./data/compare_${k}_${m}_${sc}.json`).then(r => r.json());
  }
  if(p === "/api/security"){
    const k = params.get("key");
    return fetch(k ? `./data/security_${slug(k)}.json` : "./data/security_default.json").then(r => r.json());
  }
  if(p === "/api/run"){
    const k = slug(params.get("key")), rid = params.get("run_id");
    if(!window.__STATIC_RUNS__[k]){
      window.__STATIC_RUNS__[k] = fetch(`./data/runs_${k}.json`).then(r => r.json());
    }
    const map = await window.__STATIC_RUNS__[k];
    if(!(rid in map)) throw new Error("Run not found in static snapshot");
    return map[rid];
  }
  if(p === "/api/demo"){
    return fetch("./data/demo.json").then(r => r.json());
  }
  throw new Error("Unsupported static endpoint: " + p);
}
</script>
"""


def export(out_dir: Path | None = None) -> Path:
    target = out_dir or (ROOT / "docs")
    data_dir = target / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    app = create_app(extra_hosts=("testserver",))
    with TestClient(app) as client:
        project = client.get("/api/project").json()
        _write_json(data_dir / "project.json", project)

        sources_payload = client.get("/api/sources").json()
        _write_json(data_dir / "sources.json", sources_payload)

        sources = sources_payload.get("sources", [])
        sec_default_written = False
        latest_demo: dict[str, Any] | None = None

        for src in sources:
            key = src["key"]
            kslug = _slug(key)

            exp = client.get("/api/experiment", params={"key": key}).json()
            _write_json(data_dir / f"experiment_{kslug}.json", exp)

            if src.get("kind") in {"crash-test", "trial", "main", "pilot", "pilot-extra"}:
                for m in src.get("models", []):
                    alias = m["alias"]
                    for scope in ("broken", "all"):
                        cmp_resp = client.get(
                            "/api/compare",
                            params={"key": key, "model": alias, "scope": scope},
                        )
                        if cmp_resp.status_code == 200:
                            _write_json(
                                data_dir / f"compare_{kslug}_{_slug(alias)}_{scope}.json",
                                cmp_resp.json(),
                            )

            if src.get("kind") in {"security", "prompt_injection"} or "security" in key:
                sec = client.get("/api/security", params={"key": key}).json()
                _write_json(data_dir / f"security_{kslug}.json", sec)
                if not sec_default_written:
                    _write_json(data_dir / "security_default.json", sec)
                    sec_default_written = True

            if src.get("kind") == "demo":
                latest_demo = {"state": "done", "key": key, "runs": len(exp.get("rows", []))}

            runs_map: dict[str, Any] = {}
            for row in exp.get("rows", []):
                rid = row["run_id"]
                runs_map[rid] = client.get("/api/run", params={"key": key, "run_id": rid}).json()
            _write_json(data_dir / f"runs_{kslug}.json", runs_map)

        if not sec_default_written:
            _write_json(data_dir / "security_default.json", {"rows": []})
        _write_json(data_dir / "demo.json", latest_demo or {"state": "done"})

    html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    patched = html.replace(
        "async function api(path, opt){ const r = await fetch(path, opt);",
        "async function api(path, opt){ return __staticApi(path, opt); }\nasync function __liveApi(path, opt){ const r = await fetch(path, opt);",
        1,
    )
    if patched == html:
        raise RuntimeError("Could not locate api() helper in dashboard/index.html")
    patched = patched.replace("<script>", STATIC_SHIM + "\n<script>", 1)
    (target / "index.html").write_text(patched, encoding="utf-8")
    return target


if __name__ == "__main__":
    dest = export()
    print(f"Exported static dashboard to {dest}")
