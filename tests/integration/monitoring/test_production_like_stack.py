"""Integration checks for the production-like Docker Compose test stack.

These tests exercise real service-to-service wiring: Nginx to the API, the API
and exporters to Prometheus, Prometheus to Alertmanager, and Grafana to
Prometheus. They assume ``docker-compose.test.yml`` is running; when the stack
is not reachable they skip so the integration suite can still run against the
standalone MongoDB and Qdrant services.

The stack URLs can be overridden with ``TEST_STACK_*_URL`` environment
variables when the Compose ports are remapped.
"""

import os
import re
import time

import httpx
import pytest

pytestmark = pytest.mark.integration

NGINX_URL = os.environ.get("TEST_STACK_NGINX_URL", "http://127.0.0.1:8080").rstrip("/")
API_URL = os.environ.get("TEST_STACK_API_URL", "http://127.0.0.1:8000").rstrip("/")
PROMETHEUS_URL = os.environ.get(
    "TEST_STACK_PROMETHEUS_URL", "http://127.0.0.1:9090"
).rstrip("/")
ALERTMANAGER_URL = os.environ.get(
    "TEST_STACK_ALERTMANAGER_URL", "http://127.0.0.1:9093"
).rstrip("/")
GRAFANA_URL = os.environ.get("TEST_STACK_GRAFANA_URL", "http://127.0.0.1:3000").rstrip(
    "/"
)
MONGODB_EXPORTER_URL = os.environ.get(
    "TEST_STACK_MONGODB_EXPORTER_URL", "http://127.0.0.1:9216"
).rstrip("/")
CADVISOR_URL = os.environ.get(
    "TEST_STACK_CADVISOR_URL", "http://127.0.0.1:8082"
).rstrip("/")
NODE_EXPORTER_URL = os.environ.get(
    "TEST_STACK_NODE_EXPORTER_URL", "http://127.0.0.1:9100"
).rstrip("/")

GRAFANA_AUTH = (
    os.environ.get("TEST_STACK_GRAFANA_USER", "test-admin"),
    os.environ.get("TEST_STACK_GRAFANA_PASSWORD", "test-admin-password"),
)

EXPECTED_PROMETHEUS_JOBS = {
    "prometheus",
    "api",
    "qdrant",
    "mongodb",
    "cadvisor",
    "node-exporter",
}

EXPECTED_DASHBOARD_UIDS = {
    "mini-rag-api",
    "mini-rag-infrastructure",
    "mini-rag-mongodb",
    "mini-rag-qdrant",
    "mini-rag-rag",
}


@pytest.fixture(scope="session")
def stack_client():
    with httpx.Client(timeout=10.0) as client:
        try:
            client.get(f"{NGINX_URL}/healthz").raise_for_status()
            client.get(f"{PROMETHEUS_URL}/-/ready").raise_for_status()
        except httpx.HTTPError as exc:
            pytest.skip(f"Production-like Compose test stack is not running: {exc}")
        yield client


def _get(client: httpx.Client, url: str, **kwargs) -> httpx.Response:
    response = client.get(url, **kwargs)
    response.raise_for_status()
    return response


def _wait_for(predicate, description: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None

    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            last_error = exc
        time.sleep(2)

    pytest.fail(f"Timed out waiting for {description}: {last_error}")


def _prometheus_query(client: httpx.Client, query: str) -> list[dict]:
    response = _get(
        client,
        f"{PROMETHEUS_URL}/api/v1/query",
        params={"query": query},
    )
    payload = response.json()
    assert payload["status"] == "success", payload
    return payload["data"]["result"]


def test_nginx_proxies_api_and_keeps_metrics_private(stack_client):
    health = _get(stack_client, f"{NGINX_URL}/healthz")
    assert health.text.strip() == "ok"

    proxied = _get(stack_client, f"{NGINX_URL}/api/v1/")
    direct = _get(stack_client, f"{API_URL}/api/v1/")
    assert proxied.json() == direct.json()

    assert stack_client.get(f"{NGINX_URL}/metrics").status_code == 404


def test_api_metrics_are_scraped_by_prometheus(stack_client):
    _get(stack_client, f"{API_URL}/api/v1/")

    metrics = _get(stack_client, f"{API_URL}/metrics").text
    assert "http_requests_total" in metrics
    assert "http_request_duration_seconds" in metrics

    _wait_for(
        lambda: bool(
            _prometheus_query(
                stack_client,
                'count(http_requests_total{job="api"})',
            )
        ),
        description="Prometheus to ingest API request metrics",
    )


def test_prometheus_scrapes_all_stack_targets(stack_client):
    observed: dict[str, float] = {}

    def all_targets_up() -> bool:
        result = _prometheus_query(stack_client, "up")
        observed.clear()
        observed.update(
            {
                item["metric"].get("job", ""): float(item["value"][1])
                for item in result
            }
        )
        if not EXPECTED_PROMETHEUS_JOBS <= observed.keys():
            return False
        return all(observed[job] == 1.0 for job in EXPECTED_PROMETHEUS_JOBS)

    try:
        _wait_for(
            all_targets_up,
            description="every Prometheus target to report up",
            timeout=90.0,
        )
    except pytest.fail.Exception:
        missing = EXPECTED_PROMETHEUS_JOBS - observed.keys()
        pytest.fail(
            f"Prometheus targets missing={sorted(missing)} observed={observed}"
        )


def test_prometheus_discovers_alertmanager(stack_client):
    def alertmanager_connected() -> bool:
        response = _get(stack_client, f"{PROMETHEUS_URL}/api/v1/alertmanagers")
        active = response.json()["data"]["activeAlertmanagers"]
        return any("alertmanager:9093" in entry["url"] for entry in active)

    _wait_for(
        alertmanager_connected,
        description="Prometheus to discover Alertmanager",
    )


def test_alertmanager_uses_test_only_receiver(stack_client):
    status = _get(stack_client, f"{ALERTMANAGER_URL}/api/v2/status")
    assert status.status_code == 200

    receivers = _get(stack_client, f"{ALERTMANAGER_URL}/api/v2/receivers").json()
    assert {receiver["name"] for receiver in receivers} == {"test-null"}


def test_grafana_provisions_prometheus_datasource(stack_client):
    health = _get(stack_client, f"{GRAFANA_URL}/api/health").json()
    assert health["database"] == "ok"

    datasource = _get(
        stack_client,
        f"{GRAFANA_URL}/api/datasources/uid/prometheus",
        auth=GRAFANA_AUTH,
    ).json()
    assert datasource["type"] == "prometheus"
    assert datasource["url"] == "http://prometheus:9090"


def test_grafana_queries_prometheus_through_datasource_proxy(stack_client):
    def grafana_can_query() -> bool:
        response = stack_client.get(
            f"{GRAFANA_URL}/api/datasources/proxy/uid/prometheus/api/v1/query",
            params={"query": 'up{job="api"}'},
            auth=GRAFANA_AUTH,
        )
        if response.status_code != 200:
            return False
        result = response.json().get("data", {}).get("result", [])
        return bool(result) and float(result[0]["value"][1]) == 1.0

    _wait_for(
        grafana_can_query,
        description="Grafana to query Prometheus through its datasource",
    )


def test_grafana_provisions_dashboards(stack_client):
    def dashboards_loaded() -> bool:
        response = _get(
            stack_client,
            f"{GRAFANA_URL}/api/search",
            params={"query": "Mini-RAG"},
            auth=GRAFANA_AUTH,
        )
        uids = {item["uid"] for item in response.json()}
        return EXPECTED_DASHBOARD_UIDS <= uids

    _wait_for(
        dashboards_loaded,
        description="Grafana to provision the Mini-RAG dashboards",
    )


def test_mongodb_exporter_reports_mongodb_up(stack_client):
    metrics = _get(stack_client, f"{MONGODB_EXPORTER_URL}/metrics").text
    assert re.search(
        r"^mongodb_up(?:\{[^}]*\})? 1(?:\.0+)?$",
        metrics,
        flags=re.MULTILINE,
    ), metrics[:2000]


def test_node_exporter_collects_host_metrics(stack_client):
    metrics = _get(stack_client, f"{NODE_EXPORTER_URL}/metrics").text
    assert "node_cpu_seconds_total" in metrics


def test_cadvisor_collects_container_metrics(stack_client):
    metrics = _get(stack_client, f"{CADVISOR_URL}/metrics").text
    assert "container_cpu_usage_seconds_total" in metrics
