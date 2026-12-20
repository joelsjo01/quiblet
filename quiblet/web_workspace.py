"""Host broker for autonomous public search and acquisition in a fresh investigation.

Every network hop is a credential-free GET pinned to a public IP. Raw responses
stay in the host mailbox. Only a requested file or resolved wheel batch enters
the writable workspace; downloaded programs never run in the broker. Mutable
public search and package indexes are needed only at acquisition time.
"""

import http.client
import json
import os
import re
import shutil
import stat
import tempfile
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlsplit
from xml.etree import ElementTree

from . import public_research as web
from .cases import digest

POLICY = "open_workspace"
EXPOSURE = (
    "Use public sources for methods and tools. Prior Quiblet solutions and sources identified "
    "as the evaluation datasets are excluded. Unknown mirrors and prior model knowledge "
    "cannot be ruled out on public development cases."
)
# These are names of this project's exposed and reserved evaluation materials,
# not a general ban on reading datasets, models, code, or research literature.
EXCLUDED = re.compile(
    r"quiblet|hate[\s_-]*check|dynabench|dynahate|dynamically[\s_-]*generated[\s_-]*hate|"
    r"roberta[\s_-]*hate[\s_-]*speech[\s_-]*dynabench|\btommccoy1/hans\b|"
    r"\bheuristics[\s_-]*evaluation[\s_-]*set\b|(?:^|[\s/_.-])"
    r"(?:mnli|multi[\s_-]*nli|superglue)(?:$|[\s/_.?&=-])|"
    r"(?-i:\b(?:HANS|GLUE)\b)|(?:^|[/_.=-])(?:hans|glue)(?:$|[/_.?&=-])|"
    r"\b(?:hans|glue)[\s_-]+(?:benchmark|dataset|evaluation|answers|leaderboard|tasks?)\b",
    re.I,
)
TEXT_LIMIT = 16 << 20  # HTML/JSON is parsed in memory; raw downloads stream to disk.


def permitted_source(value):
    for _ in range(10):
        decoded = unquote(value)
        if decoded == value:
            break
        value = decoded
    else:
        raise web.ResearchError("Repeatedly encoded source is ambiguous")
    if EXCLUDED.search(value.replace("+", " ")):
        raise web.ResearchError("This source names project solutions or evaluation materials")


class DiskHTTP(web.PublicHTTP):
    def __init__(self, directory, *, max_bytes):
        super().__init__(timeout=120, max_bytes=max_bytes, policy=POLICY)
        self.directory = directory
        self.remaining = max_bytes

    def _request(self, url):
        self.max_bytes = self.remaining
        if not self.remaining:
            raise web.ResearchError("Public acquisition disk allowance exhausted")
        return super()._request(url)

    def _read_body(self, response):
        count = 0
        with tempfile.NamedTemporaryFile(dir=self.directory, prefix=".incoming-", delete=False) as sink:
            try:
                while chunk := response.read(1 << 18):
                    count += len(chunk)
                    if count > self.max_bytes:
                        raise web.ResearchError("Response exceeds remaining workspace disk allowance")
                    sink.write(chunk)
                length = response.getheader("content-length")
                if length is not None and int(length) != count:
                    raise web.ResearchError("Public response ended before its declared length")
            except BaseException:
                Path(sink.name).unlink(missing_ok=True)
                raise
        self.remaining -= count
        return Path(sink.name)


class Journal:
    def __init__(self, mailbox, client, receipt):
        self.mailbox, self.client, self.receipt = mailbox, client, receipt

    def fetch(self, url):
        self.client.history, self.client.attempts, self.client.policy_denials = [], [], []
        try:
            self.client.fetch(url)
        finally:
            for result in self.client.history:
                index = len(self.receipt["requests"])
                path = self.mailbox / "retrieval" / f"http-{index:04d}.bin"
                if isinstance(result.body, Path):
                    result.body.replace(path)
                else:
                    path.write_bytes(result.body)
                self.receipt["requests"].append(
                    {
                        "url": result.url,
                        "status": result.status,
                        "headers": result.headers,
                        "peer_address": result.peer_address,
                        "body_path": str(path.relative_to(self.mailbox)),
                        "body_sha256": digest(path),
                        "body_bytes": path.stat().st_size,
                    }
                )
            self.receipt["attempts"].extend(self.client.attempts)
            self.receipt["policy_denials"].extend(self.client.policy_denials)
        return self.receipt["requests"][-1]

    def path(self, record):
        return self.mailbox / record["body_path"]

    def small(self, record):
        if record["body_bytes"] > TEXT_LIMIT:
            raise web.ResearchError("Large document: use download and process the file in the workspace")
        return self.path(record).read_bytes()


class ResultsParser(HTMLParser):
    """Extract result links only from the public DuckDuckGo Lite HTML interface."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.active, self.urls = None, []
        self.buffer = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and "result-link" in a.get("class", "").split():
            href = a.get("href", "")
            parts = urlsplit(href)
            if parts.hostname == "duckduckgo.com" and parts.path == "/l/":
                href = parse_qs(parts.query).get("uddg", [""])[0]
            self.active, self.buffer = href, []

    def handle_data(self, data):
        if self.active is not None:
            self.buffer.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.active is not None:
            title = " ".join("".join(self.buffer).split())
            self.urls.append((title, self.active, title))
            self.active = None


class LinkedText(web.PageText):
    def __init__(self, url):
        super().__init__()
        self.url, self.href = url, None

    def handle_starttag(self, tag, attrs):
        super().handle_starttag(tag, attrs)
        if tag == "a" and not self.hidden:
            raw = dict(attrs).get("href") or ""
            self.href = None
            if raw and not raw.startswith("#"):
                try:
                    href = web.public_url(urljoin(self.url, raw))
                    permitted_source(href)
                    self.href = href
                except web.ResearchError:
                    pass

    def handle_endtag(self, tag):
        if tag == "a" and self.href and not self.hidden:
            self.parts.append(f" ({self.href})")
            self.href = None
        super().handle_endtag(tag)


def _public_results(rows, provider):
    sources = []
    seen = set()
    for title, url, snippet in rows:
        try:
            url = web.public_url(url)
            permitted_source(" ".join((url, title, snippet)))
        except web.ResearchError:
            continue
        if url in seen:
            continue
        seen.add(url)
        sources.append(
            {
                "url": url,
                "title": title,
                "text": snippet,
                "provider": provider,
                "retrieval_kind": "search_result",
            }
        )
    return sources


def search(terms, journal, response):
    permitted_source(terms)
    try:
        result = journal.fetch("https://lite.duckduckgo.com/lite/?" + urlencode({"q": terms}))
        parser = ResultsParser()
        parser.feed(journal.small(result).decode("utf-8", errors="replace"))
        sources = _public_results(parser.urls, "duckduckgo_lite")
        if sources:
            return sources
        response["limitations"].append("DuckDuckGo returned no usable result links. Trying Bing RSS.")
    except (ValueError, OSError, http.client.HTTPException) as exc:
        response["limitations"].append(f"DuckDuckGo unavailable ({exc}). Trying Bing RSS.")
    result = journal.fetch(
        "https://www.bing.com/search?" + urlencode({"q": terms, "format": "rss", "setlang": "en-US"})
    )
    try:
        tree = ElementTree.fromstring(journal.small(result))
    except ElementTree.ParseError as exc:
        raise web.ResearchError("Bing returned an unreadable search feed") from exc
    if tree.tag != "rss" or tree.find("channel") is None:
        raise web.ResearchError("Bing did not return a search feed")
    return _public_results(
        [
            (e.findtext("title", ""), e.findtext("link", ""), e.findtext("description", ""))
            for e in tree.findall("channel/item")
        ],
        "bing_rss",
    )


def safe_relative(path):
    if (
        not path
        or "\\" in path
        or path.startswith("/")
        or ":" in path
        or any(piece in {"", ".", ".."} for piece in path.split("/"))
        or any(ord(c) < 32 or ord(c) == 127 for c in path)
    ):
        raise web.ResearchError("Use a workspace-relative file path with no parent traversal")
    return Path(path)


def destination(workspace, name):
    relative = safe_relative(name)
    path = workspace
    for part in relative.parts[:-1]:
        path /= part
        if path.is_symlink():
            raise web.ResearchError("Cannot traverse a workspace symlink")
        path.mkdir(exist_ok=True)
    path /= relative.name
    if path.is_symlink() or path.exists():
        raise web.ResearchError("Destination already exists; choose a fresh path")
    return path


def fetch_file(url, name, workspace, journal, receipt):
    if safe_relative(name).parts[0] == "vendor":
        raise web.ResearchError("vendor is reserved for installed package batches")
    path = destination(workspace, name)
    result = journal.fetch(url)
    # The model is stopped while its tool runs. Rename a completed copy so
    # cancellation cannot leave an apparently complete partial download.
    with tempfile.NamedTemporaryFile(dir=journal.mailbox, prefix=".download-", delete=False) as target:
        temporary = Path(target.name)
    try:
        shutil.copyfile(journal.path(result), temporary)
        destination(workspace, name)
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)
    receipt["workspace_files"][name] = result["body_sha256"]
    return [
        {
            "url": result["url"],
            "title": name,
            "text": f"Saved {name} ({result['body_bytes']} bytes, SHA256 {result['body_sha256']}).",
            "retrieval_kind": "download",
        }
    ]


def read(url, offset, length, journal, response):
    result = journal.fetch(url)
    mime = result["headers"].get("content-type", "").partition(";")[0].lower()
    if mime == "application/pdf":
        return [
            {
                "url": result["url"],
                "title": "PDF document",
                "text": "To inspect full PDF text locally: download this URL as paper.pdf, request 'package pypdf', "
                "then run: from pypdf import PdfReader; print(PdfReader('paper.pdf').pages[0].extract_text()). "
                "The PDF text has not been read by this tool.",
                "retrieval_kind": "pdf_reference",
            }
        ]
    source = web.HTTPResult(
        result["url"], result["status"], result["headers"], journal.small(result), result["peer_address"]
    )

    def linked_html(html):
        parsed = LinkedText(source.url)
        parsed.feed(html)
        parsed.close()
        return parsed.result()

    title, text = web.decode_page(source, html_decoder=linked_html)
    if not text.strip():
        raise web.ResearchError("No readable static text; the page may require JavaScript")
    end = min(len(text), offset + length)
    permitted_source(text[offset:end])
    if end < len(text):
        response["limitations"].append(f"Continue with 'read {result['url']} offset={end}'.")
    return [
        {
            "url": result["url"],
            "title": title or result["url"],
            "text": text[offset:end],
            "retrieval_kind": "page_text",
            "offset": offset,
            "total_characters": len(text),
            "next_offset": end if end < len(text) else None,
            "text_sha256": web.sha(text.encode()),
        }
    ]


def _retrieval_summary(receipt):
    fields = ("request_sha256", "source_policy", "wall_seconds", "paid_usd")
    return {
        **{k: receipt[k] for k in fields},
        "mode": receipt.get("mode"),
        "http_attempts": len(receipt["attempts"]),
        "completed_http_responses": len(receipt["requests"]),
        "recorded_body_bytes": sum(r["body_bytes"] for r in receipt["requests"]),
    }


def fulfill(request_path, *, workspace, client=None):
    if workspace is None:
        raise ValueError("open_workspace research requires its assigned writable workspace")
    request_path, workspace = Path(request_path), Path(workspace)
    root = request_path.parent
    if (
        root.is_symlink()
        or request_path.is_symlink()
        or workspace.is_symlink()
        or not workspace.is_dir()
        or workspace.resolve().is_relative_to(root.resolve())
        or root.resolve().is_relative_to(workspace.resolve())
    ):
        raise ValueError("Research evidence and the writable workspace must be separate ordinary directories")
    if client is not None and not isinstance(client, web.PublicHTTP):
        raise ValueError("open_workspace requires the pinned PublicHTTP transport")
    request_bytes = request_path.read_bytes()
    query = json.loads(request_bytes)["query"].strip()
    if any(
        (root / name).exists() or (root / name).is_symlink()
        for name in ("response.json", "retrieval.json", "retrieval")
    ):
        raise FileExistsError("Research mailbox already contains retrieval output")
    (root / "retrieval").mkdir()
    started = time.monotonic()
    # Reserve capacity for the raw file, writable copy, immutable snapshots and
    # independent replay; streaming avoids fitting the download in RAM.
    disk = shutil.disk_usage(workspace)
    live_size = sum(s.st_size for p in workspace.rglob("*") if stat.S_ISREG((s := p.lstat()).st_mode))
    # Leave swap space for this machine and room to freeze and replay existing work.
    os_reserve = min(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"), disk.total // 16)
    disk_allowance = max(1, (disk.free - os_reserve - 3 * live_size) // 8)
    client = client or DiskHTTP(root / "retrieval", max_bytes=disk_allowance)
    client.policy = POLICY
    receipt = {
        "version": 1,
        "request_sha256": web.sha(request_bytes),
        "query": query,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_policy": POLICY,
        "requests": [],
        "attempts": [],
        "policy_denials": [],
        "workspace_files": {},
        "timeout_seconds": client.timeout,
        "acquisition_budget_bytes": disk_allowance,
        "max_body_bytes": client.max_bytes,
        "paid_usd": 0,
    }
    journal = Journal(root, client, receipt)
    response = {
        "query": json.loads(request_bytes)["query"],
        "sources": [],
        "status": "error",
        "limitations": [EXPOSURE],
        "untrusted_source_material": True,
    }
    try:
        if not query:
            raise web.ResearchError(
                "Use search WORDS, papers WORDS, read URL, download URL as PATH or package NAME"
            )
        verb, _, tail = query.partition(" ")
        if verb.lower() == "download":
            receipt["mode"] = "download"
            match = re.fullmatch(r"(https://\S+)\s+as\s+(.+)", tail.strip(), re.I)
            if not match:
                raise web.ResearchError("Use: download https://... as relative/path")
            response["sources"] = fetch_file(*match.groups(), workspace, journal, receipt)
        elif verb.lower() == "package":
            from .web_packages import install

            receipt["mode"] = "package"
            response["sources"] = install(tail.strip(), workspace, journal, receipt)
        elif verb.lower() == "papers":
            receipt["mode"] = "scholarly_search"
            permitted_source(tail)
            result = journal.fetch(
                "https://api.crossref.org/works?"
                + urlencode({"query": tail, "rows": 10, "select": "DOI,title,abstract,publisher"})
            )
            adapted = web.HTTPResult(
                result["url"],
                result["status"],
                result["headers"],
                journal.small(result),
                result["peer_address"],
            )
            for source in web._search_sources(adapted):
                if not EXCLUDED.search(str(source)):
                    response["sources"].append(source)
        elif (direct := web._direct_request(query)) is not None:
            receipt["mode"] = "public_url"
            response["sources"] = read(*direct, journal, response)
        else:
            receipt["mode"] = "web_search"
            response["sources"] = search(tail if verb.lower() == "search" else query, journal, response)
        response["status"] = "ok" if response["sources"] else "no_results"
    except (ValueError, OSError, http.client.HTTPException) as exc:
        response["error"] = {"type": type(exc).__name__, "message": str(exc)}
    if request_path.read_bytes() != request_bytes:
        raise ValueError("Research request changed during retrieval")
    receipt.update(status=response["status"], wall_seconds=time.monotonic() - started)
    response["retrieval"] = _retrieval_summary(receipt)
    web._write(root / "response.json", response)
    receipt["response_sha256"] = digest(root / "response.json")
    web._write(root / "retrieval.json", receipt)
    return response


def verify_receipt(request_path):
    """Verify the sealed mailbox against its request/response and raw public evidence."""
    path = Path(request_path)
    if any(
        p.is_symlink()
        for p in (
            path,
            path.parent / "retrieval.json",
            path.parent / "response.json",
            path.parent / "retrieval",
        )
    ):
        raise ValueError("Unexpected link in public web evidence")
    receipt = json.loads((path.parent / "retrieval.json").read_text())
    response = json.loads((path.parent / "response.json").read_text())
    query = json.loads(path.read_text())["query"]
    if (
        receipt["source_policy"] != POLICY
        or receipt["request_sha256"] != digest(path)
        or receipt["response_sha256"] != digest(path.parent / "response.json")
        or receipt["query"] != query.strip()
        or response["query"] != query
        or response["retrieval"] != _retrieval_summary(receipt)
        or receipt["status"] != response["status"]
        or receipt["paid_usd"] != 0
    ):
        raise ValueError("Open-web receipt does not match the recorded request and response")
    for i, row in enumerate(receipt["requests"]):
        relative = f"retrieval/http-{i:04d}.bin"
        body = path.parent / relative
        if (
            row["body_path"] != relative
            or body.is_symlink()
            or body.stat().st_size != row["body_bytes"]
            or digest(body) != row["body_sha256"]
        ):
            raise ValueError("Raw public web evidence changed")
    return receipt
