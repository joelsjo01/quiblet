"""Cold investigator internet tools never run downloaded code on the host."""

import io
import json
from zipfile import ZipFile

import pytest

from quiblet import public_research as broker, web_workspace as web


class HTTP(broker.PublicHTTP):
    def __init__(self, responses):
        super().__init__()
        self.responses = iter(responses)

    def _request(self, url):
        body, headers, status = next(self.responses)
        return broker.HTTPResult(url, status, headers, body, "1.1.1.1")


def source(body, mime="text/plain", **headers):
    return body, {"content-type": mime, **headers}, 200


def tool(tmp, query, responses, *, index=0):
    work = tmp / "work"
    work.mkdir(exist_ok=True)
    request = tmp / f"m{index}" / "request.json"
    request.parent.mkdir()
    request.write_text(json.dumps({"query": query}))
    answer = broker.fulfill(request, workspace=work, policy="open_workspace", client=HTTP(responses))
    receipt = web.verify_receipt(request)
    return answer, receipt


def test_web_search_provides_clickable_filtered_links_and_no_result_body(tmp_path):
    html = b"""<a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F">Python docs</a>
           <a class="result-link" href="https://example.com/quiblet">Known project solution</a>"""
    answer, receipt = tool(tmp_path, "search python docs", [source(html, "text/html")])
    assert [row["url"] for row in answer["sources"]] == ["https://docs.python.org/"]
    assert answer["status"] == "ok" and len(receipt["requests"]) == 1
    assert list((tmp_path / "work").iterdir()) == []


def test_ordinary_research_terms_can_mention_glue_code():
    web.permitted_source("Python glue code for running an experiment")
    for source in (
        "https://huggingface.co/datasets/nyu-mll/glue",
        "GLUE",
        "the lowercase hans dataset",
        "https://example.org/quiblet",
    ):
        with pytest.raises(broker.ResearchError):
            web.permitted_source(source)


def test_search_fallback_keeps_both_request_records(tmp_path):
    feed = b"<rss><channel><item><title>Docs</title><link>https://example.org/</link><description>About it</description></item></channel></rss>"
    answer, receipt = tool(tmp_path, "python docs", [source(b"challenge"), source(feed)])
    assert answer["sources"][0]["provider"] == "bing_rss"
    assert len(receipt["requests"]) == 2 and len(answer["limitations"]) == 2


def test_full_text_paging_download_integrity_and_tampering(tmp_path):
    answer, _ = tool(tmp_path, "read https://example.org/a offset=1 length=2", [source(b"abcdef")])
    assert answer["sources"][0]["text"] == "bc" and answer["sources"][0]["next_offset"] == 3
    result, receipt = tool(
        tmp_path, "download https://example.org/a as inputs/x.bin", [source(b"abcdef")], index=1
    )
    assert result["status"] == "ok" and (tmp_path / "work/inputs/x.bin").read_bytes() == b"abcdef"
    assert receipt["workspace_files"] == {"inputs/x.bin": broker.sha(b"abcdef")}
    (tmp_path / "m1/retrieval/http-0000.bin").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="evidence"):
        web.verify_receipt(tmp_path / "m1/request.json")


@pytest.mark.parametrize("name", ["../outside", "/tmp/outside", "a/../b", "vendor/example", "ref/x"])
def test_destinations_are_workspace_only_and_cannot_follow_aliases(tmp_path, name):
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "ref").symlink_to(tmp_path)
    response, receipt = tool(tmp_path, "download https://example.org/a as " + name, [])
    assert response["status"] == "error" and receipt["attempts"] == []


def test_protected_source_filtered_at_redirect_and_search(tmp_path):
    response, receipt = tool(
        tmp_path,
        "download https://example.org/a as raw",
        [(b"", {"location": "https://github.com/data/%2568atecheck"}, 302)],
    )
    assert response["status"] == "error" and len(receipt["policy_denials"]) == 1
    assert not (tmp_path / "work/raw").exists()
    response, receipt = tool(tmp_path, "search Quiblet previous solutions", [], index=1)
    assert response["status"] == "error" and not receipt["attempts"]


def wheel(name, *, requires=None, files=None):
    filename = f"{name}-1.0-py3-none-any.whl"
    memory = io.BytesIO()
    with ZipFile(memory, "w") as z:
        meta = f"Metadata-Version: 2.2\nName: {name}\nVersion: 1.0\n"
        for dep in requires or []:
            meta += "Requires-Dist: " + dep + "\n"
        z.writestr(f"{name}-1.0.dist-info/METADATA", meta + "\n")
        for path, data in (files or {f"{name}.py": "answer=42\n"}).items():
            z.writestr(path, data)
    b = memory.getvalue()
    f = {
        "filename": filename,
        "packagetype": "bdist_wheel",
        "digests": {"sha256": broker.sha(b)},
        "url": f"https://files.pythonhosted.org/{filename}",
    }
    index = {"info": {"name": name}, "releases": {"1.0": [f]}}
    return [source(json.dumps(index).encode(), "application/json"), source(b, "application/octet-stream")]


def test_install_wheel_group_without_host_imports_and_keep_exact_hashes(tmp_path):
    import sys

    deps = wheel("quibltestlib", requires=["quibltestdep==1.0"]) + wheel("quibltestdep")
    response, receipt = tool(tmp_path, "package quibltestlib==1.0", deps)
    assert response["status"] == "ok", response
    assert len(receipt["requests"]) == 4
    assert [(p["name"], p["version"]) for p in receipt["packages"]] == [
        ("quibltestdep", "1.0"),
        ("quibltestlib", "1.0"),
    ]
    assert "quibltestlib" not in sys.modules
    for rel, checksum in receipt["workspace_files"].items():
        assert web.digest(tmp_path / "work" / rel) == checksum
    answer2, receipt2 = tool(tmp_path, "package quibltestlib", [], index=1)
    assert answer2["status"] == "ok" and receipt2["workspace_files"] == {} and receipt2["attempts"] == []


@pytest.mark.parametrize(
    "bad,requests",
    [
        ("direct", lambda: wheel("quibltestlib", requires=["bad @ https://example.org/bad.whl"])),
        ("path", lambda: wheel("quibltestlib", files={"../bad.py": "print(1)"})),
        ("startup", lambda: wheel("quibltestlib", files={"autoload.pth": "import unexpected"})),
        ("hash", lambda: [wheel("quibltestlib")[0], source(b"wrong-file")]),
    ],
)
def test_invalid_dependency_or_wheel_is_never_published(tmp_path, bad, requests):
    response, receipt = tool(tmp_path, "package quibltestlib", requests())
    assert response["status"] == "error" and receipt["workspace_files"] == {}
    assert not list((tmp_path / "work/vendor").iterdir())


def test_search_pages_can_be_followed_and_vendor_metadata_is_never_followed(tmp_path):
    html = '<title>Résumé</title><a href="/docs">docs</a><a href="/Quiblet">old code</a>'
    result, _ = tool(
        tmp_path,
        "read https://example.org/intro",
        [source(html.encode("latin1"), "text/html; charset=latin1")],
    )
    assert result["sources"][0]["title"] == "Résumé"
    assert "https://example.org/docs" in result["sources"][0]["text"]
    assert "/Quiblet" not in result["sources"][0]["text"]
    batch = tmp_path / "work/vendor/batch-1"
    batch.mkdir(parents=True)
    (batch / "evil.dist-info").symlink_to(tmp_path)
    result, receipt = tool(tmp_path, "package packaging", [], index=1)
    assert result["status"] == "error" and receipt["attempts"] == []
    assert not receipt["workspace_files"]


def test_disk_transport_bounds_cumulative_received_bytes_and_discards_partials(tmp_path):
    class Body(io.BytesIO):
        def getheader(self, name):
            return None

    http = web.DiskHTTP(tmp_path, max_bytes=7)
    assert http._read_body(Body(b"abcde")).read_bytes() == b"abcde"
    assert http.remaining == 2
    http.max_bytes = http.remaining
    with pytest.raises(broker.ResearchError, match="allowance"):
        http._read_body(Body(b"abc"))
    assert len(list(tmp_path.iterdir())) == 1

    class Truncated(Body):
        def getheader(self, name):
            return "2"

    with pytest.raises(broker.ResearchError, match="declared length"):
        http._read_body(Truncated(b"a"))
    assert len(list(tmp_path.iterdir())) == 1


def test_compressed_wheel_batch_total_expanded_bytes_bounded(tmp_path):
    from quiblet.web_packages import unpack

    _, (blob, _, _) = wheel("quibltestlib", files={"file1": "a" * 300, "file2": "a" * 300})
    wheel_path = tmp_path / "sample.whl"
    wheel_path.write_bytes(blob)
    staging = tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(broker.ResearchError, match="disk allowance"):
        unpack(wheel_path, staging, [], {}, [500])
