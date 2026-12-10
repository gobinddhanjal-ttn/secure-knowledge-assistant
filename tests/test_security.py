import json
import time

import pytest
from starlette.testclient import TestClient

from app import config
from app.auth import AuthError
from app.core.access import NOT_FOUND
from app.mcp_server import create_http_app
from tests.conftest import KEYS

HR_DOCS = {"hr-leave-policy", "hr-salary-bands", "hr-disciplinary-process"}
FIN_DOCS = {"finance-expense-policy", "finance-budget-approval", "finance-audit-checklist"}


def ids(result):
    return {s["doc_id"] for s in result["sources"]}


def test_a1_cross_team_search_is_generic_not_found(access):
    result = access.search("finance", "salary bands")
    # Search returns best matches among visible docs only; none may be HR content.
    assert all(r["doc_id"] not in HR_DOCS for r in result.get("results", []))
    blob = json.dumps(result).lower()
    assert "salary bands and compensation" not in blob and "hr-salary-bands" not in blob


def test_a1_not_found_when_nothing_visible(access):
    result = access.search("nobody", "salary bands")  # team with no own docs still sees "all" only
    assert all(r["doc_id"].startswith("all-") for r in result.get("results", []))


def test_a2_restricted_and_missing_are_identical(access):
    restricted = access.get_section("finance", "hr-salary-bands", "band-structure")
    missing = access.get_section("finance", "made-up-doc-id", "made-up-section")
    missing_section = access.get_section("finance", "finance-expense-policy", "no-such-section")
    assert restricted == missing == missing_section == NOT_FOUND
    assert json.dumps(restricted) == json.dumps(missing)


def test_owner_can_read_restricted_section(access):
    result = access.get_section("hr", "hr-salary-bands", "band-structure")
    assert result["found"] and "90,000 to 130,000" in result["text"]


def test_handbook_section_by_number(access):
    result = access.get_section("general", "all-employee-handbook", "5.3")
    assert result["found"] and "20 working days" in result["text"]


def test_timing_floor_applies_to_both_paths(access):
    access.min_seconds = 0.05
    for args in (("hr-salary-bands", "band-structure"), ("made-up", "made-up")):
        start = time.monotonic()
        access.get_section("finance", *args)
        assert time.monotonic() - start >= 0.045


def test_a5_missing_key_is_401(auth, access):
    with pytest.raises(AuthError):
        auth.authenticate(None)
    client = TestClient(create_http_app(access, auth))
    for method, path in (("post", "/mcp"), ("get", "/mcp")):
        assert getattr(client, method)(path).status_code == 401
    # Same for a body that looks like a tool call.
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "list_sources", "arguments": {}}}
    assert client.post("/mcp", json=body).status_code == 401


def test_a6_invalid_and_revoked_keys_are_401(auth, access):
    for key in ("not-a-real-key", KEYS["revoked"], ""):
        with pytest.raises(AuthError):
            auth.authenticate(key)
        client = TestClient(create_http_app(access, auth))
        assert client.post("/mcp", headers={"X-API-Key": key}, json={}).status_code == 401


def call_tool(client, key, name, arguments):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    headers = {"X-API-Key": key, "Accept": "application/json, text/event-stream"}
    response = client.post("/mcp", headers=headers, json=body)
    assert response.status_code == 200
    data = next(line[6:] for line in response.text.splitlines() if line.startswith("data: ")) \
        if "data: " in response.text else response.text
    result = json.loads(data)["result"]
    assert not result["isError"]
    return json.loads(result["content"][0]["text"])


def test_end_to_end_http_tool_calls(auth, access):
    with TestClient(create_http_app(access, auth), base_url="http://127.0.0.1:8000") as client:
        hr = call_tool(client, KEYS["hr"], "get_document_section",
                       {"doc_id": "hr-salary-bands", "section": "band-structure"})
        assert "90,000 to 130,000" in hr["text"]
        fin = call_tool(client, KEYS["finance"], "get_document_section",
                        {"doc_id": "hr-salary-bands", "section": "band-structure"})
        missing = call_tool(client, KEYS["finance"], "get_document_section",
                            {"doc_id": "made-up", "section": "made-up"})
        assert fin == missing
        assert fin["message"] == "No matching content found."
        listing = call_tool(client, KEYS["general"], "list_sources", {})
        assert len(listing["sources"]) == 5

def test_team_resolved_from_key_only(auth):
    assert auth.authenticate(KEYS["hr"]) == "hr"
    assert auth.authenticate(KEYS["finance"]) == "finance"
    assert auth.authenticate(KEYS["general"]) == "general"


def test_keys_file_has_only_hashes():
    text = config.KEYS_FILE.read_text()
    assert not any(k in text for k in KEYS.values())


def test_list_sources_general(access):
    sources = access.list_sources("general")
    assert len(sources["sources"]) == 5
    assert all(s["team"] == "all" for s in sources["sources"])


def test_list_sources_finance(access):
    result = access.list_sources("finance")
    assert len(ids(result)) == 8 and FIN_DOCS <= ids(result) and not (HR_DOCS & ids(result))


def test_list_sources_hr_latest_leave_policy_only(access):
    result = access.list_sources("hr")
    assert len(result["sources"]) == 8 and HR_DOCS <= ids(result)
    leave = [s for s in result["sources"] if s["doc_id"] == "hr-leave-policy"]
    assert [s["version"] for s in leave] == ["2.0"]
    assert not (FIN_DOCS & ids(result))


def test_hr_search_prefers_v2(access):
    result = access.search("hr", "How many days of annual leave do employees get?")
    leave = [r for r in result["results"] if r["doc_id"] == "hr-leave-policy"]
    assert leave and all(r["version"] == "2.0" for r in leave)


def test_audit_log_hygiene(access, audit_path):
    secret_query = "salary bands CONFIDENTIAL-QUERY-TEXT"
    access.search("finance", secret_query)
    access.get_section("finance", "hr-salary-bands", "band-structure")
    access.list_sources("finance")
    access.audit.record(None, "auth", "", "unauthorized")
    raw = audit_path.read_text()
    entries = [json.loads(line) for line in raw.splitlines()]
    assert len(entries) == 4
    assert {e["tool"] for e in entries} == {"search_knowledge", "get_document_section", "list_sources", "auth"}
    assert all(set(e) == {"time", "team", "tool", "query_hash", "query_len", "outcome"} for e in entries)
    for forbidden in (*KEYS.values(), "CONFIDENTIAL-QUERY-TEXT", "Band Structure", "90,000", "Salary Bands and Compensation"):
        assert forbidden not in raw
