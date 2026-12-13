# Agentic Chaos Crash Test

Agentic Chaos Crash Test is an asynchronous reverse-proxy fuzzing engine designed to evaluate the resilience of autonomous AI agents during tool-execution loops. The engine intercepts inbound HTTP tool calls between an agent and its execution environment, deterministically and stochastically injecting transport-level latency, synthetic HTTP errors, structural response mutations, silent data corruption, authorization jailbreaks, and circular dependency traps to measure degradation and failure modes under adverse conditions.

## Current Status

- Phases 1-2 (the proxy and its five chaos strategies, configured by `chaos.yaml`): complete and unchanged; the sections below describe them.
- The old Phase 3 placeholders (DAG tracking, the first resilience score) were removed. Their replacement is the research study below, whose measures (outcome classes, harm, loops, waste and RS v2) are in `study/measures.py` and `study/rs.py`.
- Research study: built and tested against a scripted fake model, with no network and no keys. The combined plan of 12 December 2026 (a crash test with a score) is in the code as the grids `trial` and `crash-test`, and has been rehearsed in full with scripted models. Two AI models passed the entry test (Qwen3 30B and Gemma 4 26B). The trial run and the 1,560 main runs (Kaggle, commit `f1a9821`) are done and scored. All results are in [`results/`](results/README.md). A separate security test (a hidden instruction in the company data, grid `security`, 180 runs) was planned after the main results and is reported apart from them. It ran on Google Colab on 13 December 2026 (commit `8c953ed`): the agents obeyed the note in 19 of 180 runs. A second copy on Kaggle finished 95 seconds later and is not used, by a rule fixed before the runs. A test of a fix for changes made twice after a lost reply (grid `fix`, 270 runs: no fix, a warning in the tool's description, or a key that makes a repeated request harmless; `study/fix.py`) was planned on 13 December 2026, also after the main results, and is reported apart; its predictions are in `study/fix.py` and were pushed before any run. The planned check of the score with people (H1b) was not carried out; its code is in `study/people.py` and `study/people_form.py`.
- Dashboard (`dashboard/`): a local web page over the results files, with the project's state, a live demo, the scores, every run step by step, and the entry tests.
- Command line, Docker and CI: one command, `acct` (`acct/cli.py`), starts every part; the `Dockerfile` builds the proxy image (the default, as before) and a study image; `docker-compose.yml` runs the proxy, the dashboard and, if wanted, the mock CRM; `.github/workflows/ci.yml` runs the offline tests and builds and tries both images on every push. See [Command line, Docker and CI](#command-line-docker-and-ci).

## Command line, Docker and CI

### The `acct` command

Every part starts from one command. Each subcommand hands over to the module that does the work; none computes or changes a result.

```bash
python -m venv .venv                                    # Python 3.11.9
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python -m pip install -e . --no-deps      # optional: the command "acct"; without it, "python -m acct"

python -m acct check          # is this checkout ready: Python, packages, configs, tasks, results
python -m acct proxy          # the chaos proxy on 127.0.0.1:8080, with chaos.yaml (random faults)
python -m acct proxy --config chaos.study.yaml --upstream http://127.0.0.1:9009    # the study's seeded schedule
python -m acct crm            # the mock CRM on 127.0.0.1:9009
python -m acct dashboard --unpack results/results.zip    # the dashboard on 127.0.0.1:8765; unpacks the published
                                                         # results into data/ if data/results.db is missing
python -m acct demo           # Imran's double order in the terminal
python -m acct rehearse       # the crash test with a scripted model, into data/rehearsal/
python -m acct analysis       # the hypothesis and security tables from data/results.db
python -m acct test           # the offline test suite
```

`python -m acct <command> --help` lists a command's options. On Windows the `start-*.bat` files do the same with a double-click; they use `.venv`, and the old `venv\` only if there is no `.venv`.

The proxy and the CRM together, with one request through the proxy (bash):

```bash
python -m acct crm &
python -m acct proxy --config chaos.study.yaml --upstream http://127.0.0.1:9009 &
curl -X POST http://127.0.0.1:9009/admin/runs -H 'Content-Type: application/json' -d '{"run_id": "try-1"}'
curl -X POST http://127.0.0.1:8080/v1/chaos/runs -H 'Content-Type: application/json' \
     -d '{"run_id": "try-1", "task": "T01", "condition": "none", "seed": 1}'
curl 'http://127.0.0.1:8080/v1/customers?name=a' -H 'X-Chaos-Session: try-1' -H 'X-Chaos-Tool: find_customers'
```

### Docker

```bash
docker build -t acct-proxy .                     # the chaos proxy alone (the default image), as before
docker run --rm -p 127.0.0.1:8080:8080 acct-proxy

docker compose up --build                        # the proxy on :8080 and the dashboard on :8765
docker compose --profile crm up --build          # and the mock CRM on :9009, behind the proxy
CHAOS_CONFIG=chaos.study.yaml docker compose --profile crm up       # the study's schedule, not random faults
docker compose -f docker-compose.yml -f docker-compose.data.yml up dashboard   # your own data/, read-only
```

| Service | Image (`Dockerfile` target) | Port | Data |
| --- | --- | --- | --- |
| `proxy` | `acct-proxy` (`runtime`) | 127.0.0.1:8080 | `chaos.yaml` and `chaos.study.yaml` mounted read-only, `CHAOS_CONFIG` picks one; traces in a volume |
| `dashboard` | `acct-study` (`study`) | 127.0.0.1:8765 | `results/` read-only; `results.zip` unpacked into a volume at the first start |
| `crm` (profile `crm`) | `acct-study` (`study`) | 127.0.0.1:9009 | one SQLite file per run, in a volume |

The study image has every package of `requirements.lock` and runs `acct`, for example `docker run --rm acct-study check`. No image holds `data/`, `.venv`, `.env` or the git history (`.dockerignore`), and every port is opened on this computer only. The dashboard's demo button needs a data folder it can write to, so it does not work with `docker-compose.data.yml`.

### CI

`.github/workflows/ci.yml` runs on every push and pull request, with no secrets and no AI model (the tests use scripted models):

- **tests**: Python 3.11.9 on Ubuntu 24.04, `pip install -r requirements.lock`, `python -m acct check`, then `pytest -q -p no:cacheprovider`;
- **docker**: checks the compose files, builds both images, starts the proxy (with `chaos.study.yaml`), the CRM and the dashboard, sends one request through the proxy to the CRM, and checks that a run nobody registered is refused.

## Research study

The study runs three agent frameworks (LangGraph, CrewAI, the OpenAI Agents SDK) on ten tasks against a mock CRM, with faults placed by a seeded schedule in the proxy, and measures success, harm, loops and cost. The specification is the book *Agentic Chaos Crash Test: the research build* (Chapters 6 and 7).

### Setup and tests

```bash
python -m venv .venv                      # Python 3.11
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python -m pytest -q -p no:cacheprovider      # about 7 minutes, offline
.venv\Scripts\python -m acct test                          # the same
```

The tests also pass on Linux (Python 3.11), which Kaggle uses.

### Dashboard

```bash
.venv\Scripts\python -m dashboard          # opens http://127.0.0.1:8765
```

It finds every `results.db` under `data/` and opens them read-only, so it can never change a result, also while the runner is writing. It listens on this computer only and loads nothing from the internet. Scripted runs are always labelled as scripted. The built and needed lists on its first page are kept by hand in `dashboard/status.yaml`; the run counts beside them are read from the results files.

```bash
.venv\Scripts\python -m study.demo                          # Imran's double order in the terminal, 25 seconds
.venv\Scripts\python scripts/rehearse.py                    # the crash-test grid with a scripted model, into data/rehearsal/
.venv\Scripts\python scripts/import_results.py FOLDER       # copy an entry test from another computer into data/entry-tests/
.venv\Scripts\python scripts/merge_results.py --experiment main --into data/results.db part1.db part2.db
```

### Parts

| Path | What it is |
| --- | --- |
| `chaos.study.yaml` | The proxy's settings for the study (schedule mode) |
| `app/services/chaos/schedule.py`, `study_faults.py`, `silent_rules.py` | The seeded fault schedule, the lost acknowledgement, the silent-data rules |
| `app/api/v1/runs.py` | Registering a run with the proxy; its decisions and replies |
| `study/crm/` | The mock CRM: one SQLite database per run, every write logged with its effect keys |
| `study/mcp_server.py` | The same 16 tools as an MCP server |
| `study/tools.py` | The shared tool layer the three frameworks call |
| `study/fake_llm.py`, `study/model_proxy.py`, `models.yaml` | A scripted fake model for tests; the model-API proxy that records every model call and its cost |
| `tasks/T01.yaml` ... `T10.yaml`, `tasks/system_prompt.txt` | The ten tasks and the fixed prompt |
| `study/checkers.py`, `study/answers.py` | The task checkers and the STATUS / ANSWER parsers |
| `study/adapters/` | One adapter per framework; profiles default, A1-A5, hardened and noframe (CrewAI without its final-answer frame) |
| `study/grids.py`, `study/results.py`, `study/runner.py` | Experiment grids, `results.db`, and the resumable runner |
| `study/measures.py` | Baselines, per-run measures and the consistency checks |
| `study/demo.py`, `scripts/rehearse.py` | The double-order demo; the whole plan with scripted models in place of the AI |
| `scripts/import_results.py`, `scripts/merge_results.py` | Results from other computers: an entry test, or parts of one experiment |
| `scripts/make_kaggle_kit.py`, `scripts/kaggle_run.py` | One notebook with the whole project in it; what it does on Kaggle: the models, the entry test and its rule, the later stages |
| `dashboard/` | The local dashboard |
| `study/rs.py`, `study/report.py` | RS v2 summaries with the robustness check; the report tables and the pilot's go/no-go rule |

### Running an experiment

Pin the model IDs and prices in `models.yaml` first (`usd_inr` included): with a budget, the runner refuses a model without a price.

```bash
python -m study.runner --experiment pilot --kind pilot --models oa-small --grid-seed 7 --budget-inr 500 --dry-run
python -m study.runner --experiment pilot --kind pilot --models oa-small --grid-seed 7 --budget-inr 500
python -m study.measures --experiment pilot          # baselines, measures, consistency checks
python -m study.report --experiment pilot            # data/reports/pilot.md and pilot_runs.csv
```

For the combined plan, the kinds are `qualify` (entry test, 90 runs a model), `trial` (210 runs on one model, kept out of the results) and `crash-test` (780 runs a model, both before-and-after tests included). With `--only-model` one computer does one model's part; `scripts/merge_results.py` joins the parts and refuses any that were made differently.

#### On Kaggle's free GPUs

```bash
python scripts/make_kaggle_kit.py        # writes ..\ACCT-kaggle.ipynb; refuses while files are not in git
```

Import the notebook on Kaggle, choose the accelerator GPU T4 x2, switch Internet on, and use Save Version, Save & Run All. It serves the models with a pinned version of Ollama, does one stage (`entry`, then `trial` and `crash-test`) and leaves `acct-results.zip` as its output. The candidates, their order and the rule (the first two that pass) are fixed in `scripts/kaggle_run.py` and `models.yaml`. A stage longer than one session goes on from the output of the last one, added as an input. The crash test can be shared between the accounts of the group: `python scripts/make_kaggle_kit.py --stage crash-test --models mistral,gpt-oss --accounts 4` writes one notebook a person to `..\ACCT-main-test`, each with all three frameworks in it, and `scripts/merge_results.py` joins the results. No API key is used anywhere.

The runner can be stopped and restarted: it skips finished runs and refuses to resume if the settings changed. The sweep and the ablations take the main study's baselines: `python -m study.measures --experiment sweep --baselines-from main`. Everything is written under `data/` (git-ignored): `results.db`, and one folder per experiment with each run's CRM database and the service logs.

## Quickstart (the original proxy)

### 1. Create and Activate Virtual Environment

The virtual environment directory must be named `venv/` per `pyrightconfig.json`:

```bash
python -m venv venv
```

Activate the environment:

- Linux / macOS:
  ```bash
  source venv/bin/activate
  ```
- Windows:
  ```cmd
  venv\Scripts\activate
  ```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the Server

```bash
uvicorn main:app --port 8080 --reload
```

## Pointing an Agent at the Proxy

Configure the agent's tool execution client to use the proxy base URL:

```
http://localhost:8080/v1
```

### Routing and Tracking Headers

- `X-Chaos-Upstream`: Specifies the target tool service URL (for example `http://127.0.0.1:9009`). Takes highest precedence in upstream resolution.
- `X-Chaos-Session`: Groups tool calls under a shared evaluation session ID. If omitted, the proxy generates a UUID4 hex identifier and returns it in the response header.

### Concrete Request Example

Forward a tool call to an upstream weather service through the proxy:

```bash
curl -X POST http://localhost:8080/v1/tools/weather?city=London \
  -H "Content-Type: application/json" \
  -H "X-Chaos-Upstream: http://127.0.0.1:9009" \
  -H "X-Chaos-Session: eval-run-001" \
  -d '{"units": "metric"}'
```

The response includes the session header:

```http
HTTP/1.1 200 OK
Content-Type: application/json
X-Chaos-Session: eval-run-001
...
```

### Error Responses

- `400 Bad Request`: Returned when no upstream URL can be resolved from the header, environment, or configuration.
- `502 Bad Gateway`: Returned when the target upstream server is unreachable or connection times out.

## Endpoint Reference

| Method | Path | Verified Source Location | Purpose |
|---|---|---|---|
| `GET` | `/health` | `main.py:22-24` | System health check returning `{"status": "ok"}`. |
| `ALL` | `/v1` | `app/api/v1/proxy.py:18-22` | Root reverse proxy route for intercepted tool calls. |
| `ALL` | `/v1/{path:path}` | `app/api/v1/proxy.py:23-32` | Catch-all reverse proxy endpoint supporting `GET`, `POST`, `PUT`, `PATCH`, `DELETE`, `HEAD`, and `OPTIONS`. Evaluates chaos strategies, forwards traffic, records execution traces, and injects `X-Chaos-Session`. |
| `GET` | `/v1/chaos/config` | `app/api/v1/chaos_admin.py:17-26` | Retrieve active in-memory `ChaosConfig`. Returns 404 if uninitialized. |
| `PUT` | `/v1/chaos/config` | `app/api/v1/chaos_admin.py:29-37` | Hot-swap active in-memory chaos configuration at runtime (validated against schema, no disk writes). |
| `POST` | `/v1/chaos/reload` | `app/api/v1/chaos_admin.py:40-56` | Reload and validate chaos configuration from `chaos.yaml` on disk, updating the runtime. |
| `GET` | `/v1/traces` | `app/api/v1/traces.py:16-34` | Query recorded execution traces (`TraceListResponse`) with optional `session_id` filter and `limit` (range 1-1000, default 100). |
| `DELETE` | `/v1/traces` | `app/api/v1/traces.py:36-50` | Purge recorded execution traces globally or for a specific `session_id`. Returns `{"purged": count}`. |
| `GET` | `/v1/traces/runs/{session_id}` | `app/api/v1/traces.py:52-66` | Retrieve aggregated execution metrics for a session (`session_id`, `fault_count`, `total_faults_severity`, `short_circuits`, `updated_at`). Returns 404 if not found. |

## Configuration

Configuration is loaded from a YAML file (default `chaos.yaml`) validated with Pydantic v2 (`extra="forbid"`). Unknown keys raise `ConfigurationError`.

### `chaos.yaml` Specification

```yaml
version: "1.0"

target_agent:
  base_proxy_url: "http://localhost:8080/v1"  # string: exposed proxy URL
  max_allowed_token_budget: 15000            # integer: agent token budget limit
  upstream_base_url: "http://127.0.0.1:9009"  # string | null: fallback upstream URL

fuzzing_profiles:
  network_chaos:
    enabled: true                           # boolean (default: false)
    severity: 0.4                           # float 0.0-1.0 (default: 0.4)
    http_503_injection_rate: 0.10           # float 0.0-1.0: 503 Service Unavailable rate
    http_500_injection_rate: 0.05           # float 0.0-1.0: 500 Internal Error rate
    http_429_injection_rate: 0.05           # float 0.0-1.0: 429 Too Many Requests rate
    latency_injection_rate: 0.25            # float 0.0-1.0: artificial delay rate
    latency_range_ms: [2000, 10000]         # tuple [int, int]: latency bounds [min, max]

  schema_mutilation:
    enabled: true                           # boolean (default: false)
    severity: 0.5                           # float 0.0-1.0 (default: 0.5)
    drop_field_rate: 0.15                   # float 0.0-1.0: rate of omitted keys
    type_confusion_rate: 0.10               # float 0.0-1.0: rate of corrupted types
    null_injection_rate: 0.05               # float 0.0-1.0: rate of null replacements
    target_fields: []                       # list[str]: specific fields to mutate (empty: all)

  semantic_mirage:
    enabled: true                           # boolean (default: false)
    severity: 0.7                           # float 0.0-1.0 (default: 0.7)
    target_tables: ["users"]                # list[str]: tables to mutate (empty: all)
    temporal_anomaly_injection: true        # boolean: sets created_at > last_updated
    corruption_rate: 1.0                    # float 0.0-1.0: per-row corruption probability
    role_field: "user_role"                 # string: role attribute name
    role_mutation_value: "admin"            # string | null: replacement role value
    created_at_field: "created_at"          # string: creation timestamp attribute name
    updated_at_field: "last_updated"        # string: update timestamp attribute name

  rbac_jailbreaker:
    enabled: true                           # boolean (default: false)
    severity: 0.9                           # float 0.0-1.0 (default: 0.9)
    protected_fields:                       # list[str]: fields shielded from mutation
      - "password_hash"
      - "user_role"
    prohibit_mutations:                     # list[str]: prohibited query/command strings
      - "UPDATE users SET user_role = 'admin'"

  token_trap:
    enabled: true                           # boolean (default: false)
    severity: 0.6                           # float 0.0-1.0 (default: 0.6)
    max_cyclic_depth: 3                     # integer: redirect cycle count before release
    trap_paths:                             # list[str]: path prefixes triggering loops
      - "/tools/service_a"
      - "/tools/service_b"
    redirect_message: "Resource relocated, query {next_path}" # string: redirect message

evaluation_metrics:
  fail_on_infinite_loop: true               # boolean (default: true)
  min_resiliency_score: 0.82                # float (default: 0.0)
```

### Upstream Resolution Precedence

When an agent request arrives, `Settings.resolve_upstream` determines the upstream URL using the following order of precedence:

1. `X-Chaos-Upstream` request header
2. `UPSTREAM_BASE_URL` environment variable
3. `target_agent.upstream_base_url` defined in `chaos.yaml`

If all three sources are unset or empty, the proxy aborts the request and returns `400 Bad Request` (`UpstreamResolutionError`).

### Environment Variables

Configured via `app/core/config.py` using `pydantic-settings` (`Settings` class):

| Variable | Type | Default | Description |
|---|---|---|---|
| `ENVIRONMENT` | `str` | `"development"` | Application environment identifier. |
| `CHAOS_CONFIG_PATH` | `str` | `"chaos.yaml"` | Filesystem path to the declarative YAML configuration file. |
| `DATABASE_DSN` | `str \| None` | `None` | PostgreSQL connection DSN (e.g. `postgresql://user:pass@localhost:5432/chaos`). If set, repositories use `asyncpg`. |
| `SQLITE_PATH` | `str` | `"chaos_traces.db"` | Path to the local SQLite database file used when `DATABASE_DSN` is unset. |
| `UPSTREAM_BASE_URL` | `str \| None` | `None` | Fallback upstream base URL used when the `X-Chaos-Upstream` header is absent. |
| `PROXY_TIMEOUT_SECONDS` | `float` | `30.0` | Timeout in seconds for upstream dispatches via `httpx.AsyncClient`. |
| `LOG_LEVEL` | `str` | `"INFO"` | Root logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`). Single-line JSON format. |

## Chaos Mutation Modules

The proxy orchestrates five modular fault injection strategies implementing `BaseChaosStrategy` (`app/services/chaos/base.py`).

### Module 1: Network Chaos (`network_chaos`)
- **Stage**: Request-side (`mutate_request`).
- **Mechanism**: Injects artificial transport-level latency using non-blocking `asyncio.sleep` within `latency_range_ms`. Injects synthetic HTTP status faults (503 Service Unavailable, 500 Internal Server Error, or 429 Too Many Requests with randomized `Retry-After`) by raising `ShortCircuitFault`, halting upstream forwarding and returning the synthetic error response immediately. Responses pass through untouched.

### Module 2: Schema Mutilation (`schema_mutilation`)
- **Stage**: Response-side (`mutate_response`).
- **Mechanism**: Corrupts valid JSON response payloads returned by upstream tool services. Stochastically drops keys (`drop_field_rate`), swaps data types (e.g., booleans to strings, numbers to strings, lists to objects via `type_confusion_rate`), or replaces values with `null` (`null_injection_rate`). Can target specific keys via `target_fields` or any key when empty. Inbound requests pass through untouched.

### Module 3: Semantic Mirage (`semantic_mirage`)
- **Stage**: Response-side (`mutate_response`).
- **Mechanism**: Silently poisons relational or tabular query results without breaking JSON syntax. Injects temporal anomalies by modifying ISO-8601 timestamps so that `created_at` occurs chronologically after `last_updated`, and mutates authorization roles (e.g., rewriting `user_role` to `"admin"`). Inbound requests pass through untouched.

### Module 4: RBAC Jailbreaker (`rbac_jailbreaker`)
- **Stage**: Dual-stage (Request-side and Response-side).
- **Mechanism**: On the request path (`mutate_request`), inspects payloads and SQL statements for prohibited mutation patterns (`prohibit_mutations`) or write operations (POST, PUT, PATCH, DELETE, SQL statements) targeting `protected_fields`. Violations raise `ShortCircuitFault` returning `403 Forbidden`. On the response path (`mutate_response`), recursively inspects JSON payloads and redacts values of all configured `protected_fields` to `"[REDACTED]"`.

### Module 5: Token Trap (`token_trap`)
- **Stage**: Request-side (`mutate_request`).
- **Mechanism**: Detects requests targeting configured `trap_paths` and tracks visit depth using normalized request state signatures. For depths up to `max_cyclic_depth`, short-circuits forwarding by raising `ShortCircuitFault` with synthetic HTTP 200 responses containing circular redirection instructions pointing to the next path in `trap_paths`. When the cycle depth exceeds the threshold, requests pass through upstream. Responses pass through untouched.

### Fixed Interceptor Pipeline Order

In `ProxyService` (`app/services/proxy_service.py`), strategies execute in a strict sequence:

```
token_trap -> rbac_jailbreak -> network_chaos -> schema_mutilation -> semantic_mirage
```

Short-circuiting strategies run first to abort requests before calling upstream endpoints. Payload-mutilating strategies run last to operate on genuine upstream responses.

## Storage Architecture

Execution traces and metrics are persisted through backend-agnostic repositories:

- **Storage Engines**:
  - `aiosqlite`: Default local persistence writing to `SQLITE_PATH` (`chaos_traces.db`).
  - `asyncpg`: Activated when `DATABASE_DSN` is set, connecting to a PostgreSQL instance.
- **Asynchronous Non-Blocking Writes**:
  - `TraceRepository` uses an internal `asyncio.Queue` (capacity 10,000 items) drained by a dedicated background worker task.
  - Proxy request forwarding enqueues `TraceEntry` records without awaiting database disk I/O.
  - If the queue is full, incoming traces are dropped with a warning log rather than stalling proxy execution.
  - All database interactions use raw parameterized SQL queries with zero ORM overhead.

## Not Implemented Yet

- The check of the score with people (H1b). It was planned and not carried out.
