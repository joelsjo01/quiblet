"""Public HTTPS transport and source parsing for the investigator research tool."""

import argparse
import hashlib
import http.client
import ipaddress
import json
import math
import re
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

from .cases import atomic_json

USER_AGENT = "Quiblet-public-research/1.0 (+https://github.com/joelsjo01/quiblet)"
PAGE_CHARACTERS = 16000
MAX_BODY_BYTES = 2 << 20
REDIRECTS = {301, 302, 303, 307, 308}


class ResearchError(ValueError):
    """An explicit failed retrieval, never an empty successful research result."""


def sha(value):
    return hashlib.sha256(value).hexdigest()


def public_url(url):
    """Validate syntax before resolving; only authenticated TLS on port 443."""
    if not isinstance(url, str) or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ResearchError("URL contains whitespace or control characters")
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
        if (
            parts.scheme.lower() != "https"
            or not host
            or parts.username is not None
            or parts.password is not None
            or port not in (None, 443)
        ):
            raise ResearchError("Use a public HTTPS URL without credentials on port 443")
        if "%" in host or "\\" in url:
            raise ResearchError("Escaped hosts and backslashes are forbidden")
        host = host.rstrip(".").encode("idna").decode("ascii").lower()
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
            raise ResearchError("Local hosts are forbidden")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address is not None and not is_public(address):
            raise ResearchError("Non-public IP address is forbidden")
        authority = f"[{host}]" if ":" in host else host
        # Percent-encode non-ASCII path/query characters; preserve existing escapes.
        path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
        query = quote(parts.query, safe="%=&?/:@!$'()*+,;~-._")
        return urlunsplit(("https", authority, path, query, ""))
    except (UnicodeError, ValueError) as error:
        if isinstance(error, ResearchError):
            raise
        raise ResearchError("Malformed public URL") from error


def is_public(address):
    return (
        address.is_global
        and not address.is_multicast
        and not address.is_unspecified
        and not address.is_reserved
        and not address.is_loopback
        and not address.is_link_local
        and not address.is_private
        and not (getattr(address, "ipv4_mapped", None) and not is_public(address.ipv4_mapped))
    )


def public_addresses(host, resolver=socket.getaddrinfo):
    values = resolver(host, 443, type=socket.SOCK_STREAM)
    addresses = list(dict.fromkeys(row[4][0] for row in values))
    if not addresses or any(not is_public(ipaddress.ip_address(value)) for value in addresses):
        raise ResearchError("DNS returned a non-public address")
    return addresses


@dataclass
class HTTPResult:
    url: str
    status: int
    headers: dict
    body: bytes | Path
    peer_address: str


class PublicHTTP:
    """Pinned public-address TLS requests; no proxies, cookies, auth or blind redirects."""

    def __init__(
        self,
        *,
        timeout=20.0,
        max_bytes=MAX_BODY_BYTES,
        max_redirects=5,
        resolver=socket.getaddrinfo,
        policy=None,
    ):
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or timeout <= 0
            or type(max_bytes) is not int
            or max_bytes < 1
            or type(max_redirects) is not int
            or max_redirects < 0
        ):
            raise ValueError("Invalid network resource safeguards")
        if policy not in (None, "open_workspace"):
            raise ValueError("Unknown public research source policy")
        self.timeout, self.max_bytes, self.max_redirects = timeout, max_bytes, max_redirects
        self.resolver, self.policy = resolver, policy
        self.history = []
        self.attempts = []
        self.policy_denials = []

    def _request(self, url):
        host = urlsplit(url).hostname
        address = public_addresses(host, self.resolver)[0]
        context = ssl.create_default_context()
        connection = http.client.HTTPSConnection(host, timeout=self.timeout, context=context)
        # Connect to the already checked literal address, never resolve the name
        # again between the public-address check and connection (DNS rebinding).
        raw = socket.create_connection((address, 443), timeout=self.timeout)
        timer = None
        try:
            connection.sock = context.wrap_socket(raw, server_hostname=host, do_handshake_on_connect=False)
            secured = connection.sock
            expired = threading.Event()

            def interrupt():
                expired.set()
                try:
                    secured.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

            # A slow peer must not renew a read timeout one byte at a time.
            timer = threading.Timer(self.timeout, interrupt)
            timer.daemon = True
            timer.start()
            connection.sock.do_handshake()
            peer = connection.sock.getpeername()[0]
            if ipaddress.ip_address(peer) != ipaddress.ip_address(address):
                raise ResearchError("Connected peer differs from checked address")
            parts = urlsplit(url)
            connection.request(
                "GET",
                parts.path + ("?" + parts.query if parts.query else ""),
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept-Encoding": "identity",
                    "Accept": "text/html,text/plain,application/json,application/xml;q=0.9,*/*;q=0.1",
                },
            )
            response = connection.getresponse()
            headers = {key.lower(): value for key, value in response.getheaders()}
            if headers.get("content-encoding", "identity").lower() not in ("", "identity"):
                raise ResearchError("Unexpected compressed body; requested identity encoding")
            length = headers.get("content-length")
            if length is not None and not re.fullmatch(r"[0-9]+", length):
                raise ResearchError("Invalid public response length")
            if length is not None and int(length) > self.max_bytes:
                raise ResearchError("Response exceeds configured download byte safeguard")
            body = self._read_body(response)
            # A socket shutdown can look like EOF on an unframed response.
            if expired.is_set():
                if isinstance(body, Path):
                    body.unlink(missing_ok=True)
                raise ResearchError("Public response timed out")
            if isinstance(body, bytes) and length is not None and len(body) != int(length):
                raise ResearchError("Public response ended before its declared length")
            return HTTPResult(url, response.status, headers, body, peer)
        finally:
            if timer is not None:
                timer.cancel()
            connection.close()
            raw.close()

    def _read_body(self, response):
        body = response.read(self.max_bytes + 1)
        if len(body) > self.max_bytes:
            raise ResearchError("Response exceeds configured download byte safeguard")
        return body

    def fetch(self, url):
        self.history = []
        self.attempts = []
        self.policy_denials = []
        seen = set()
        for _ in range(self.max_redirects + 1):
            url = public_url(url)
            if self.policy is not None:
                try:
                    from .web_workspace import permitted_source

                    permitted_source(url)
                except ResearchError as error:
                    self.policy_denials.append({"url": url, "error": str(error)})
                    raise
            if url in seen:
                raise ResearchError("Redirect cycle")
            seen.add(url)
            attempt = {"url": url, "status": "started"}
            self.attempts.append(attempt)
            started = time.monotonic()
            try:
                result = self._request(url)
                attempt.update(status="response", http_status=result.status)
            except Exception as error:
                attempt.update(status="error", error=type(error).__name__ + ": " + str(error))
                raise
            finally:
                attempt["wall_seconds"] = time.monotonic() - started
            self.history.append(result)
            if result.status not in REDIRECTS:
                if not 200 <= result.status < 300:
                    raise ResearchError(f"HTTP {result.status}; no automatic retry")
                return result
            location = result.headers.get("location")
            if not location:
                raise ResearchError("Redirect lacks a Location header")
            url = urljoin(url, location)
        raise ResearchError("Redirect safeguard exceeded")


class PageText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden, self.in_title = [], False
        self.parts, self.title = [], []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg"):
            self.hidden.append(tag)
        if not self.hidden:
            if tag == "title":
                self.in_title = True
            if tag in ("p", "br", "div", "li", "pre", "h1", "h2", "h3", "tr"):
                self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.pop()
            return
        if tag == "title":
            self.in_title = False
        if tag in ("p", "div", "li", "pre", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)
            if self.in_title:
                self.title.append(data)

    def result(self):
        return (
            " ".join("".join(self.title).split()),
            re.sub(r"\n[ \t]*\n+", "\n\n", "".join(self.parts)).strip(),
        )


def html_text(value):
    parser = PageText()
    parser.feed(value)
    parser.close()
    return parser.result()


def decode_page(result, *, html_decoder=html_text):
    mime = result.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if mime not in (
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "text/markdown",
        "application/json",
        "application/xml",
        "text/xml",
    ):
        raise ResearchError(
            "Unsupported source type: "
            + (mime or "unspecified")
            + "; request an HTML or plain-text version (PDF is not parsed)"
        )
    charset = re.search(r"charset=([\w-]+)", result.headers.get("content-type", ""), re.I)
    try:
        text = result.body.decode(charset.group(1) if charset else "utf-8", errors="replace")
    except LookupError as error:
        raise ResearchError("Unknown response character encoding") from error
    return html_decoder(text) if mime in ("text/html", "application/xhtml+xml") else (result.url, text)


def _direct_request(query):
    # Explicit read syntax provides paging without silently discarding source text.
    match = re.fullmatch(
        r"(?:read\s+|open\s+)?(https?://\S+?)(?:\s+offset=(\d+))?(?:\s+length=(\d+))?", query.strip(), re.I
    )
    if match:
        url, offset, length = match.groups()
        length = int(length or PAGE_CHARACTERS)
        if not 1 <= length <= PAGE_CHARACTERS:
            raise ResearchError(f"Read length must be 1..{PAGE_CHARACTERS}; use offset for later pages")
        return public_url(url), int(offset or 0), length
    if re.match(r"(?:read\s+|open\s+)?[A-Za-z][A-Za-z0-9+.-]*://", query.strip(), re.I):
        raise ResearchError("Malformed URL read; use 'read https://... offset=N length=N'")
    return None


def _search_sources(result):
    try:
        data = json.loads(result.body)
        if (
            not isinstance(data, dict)
            or data.get("status") != "ok"
            or not isinstance(data.get("message"), dict)
            or not isinstance(data["message"].get("items"), list)
        ):
            raise ValueError("Missing Crossref works response")
        sources = []
        for row in data["message"]["items"]:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("title", []), list)
                or any(not isinstance(t, str) for t in row.get("title", []))
            ):
                raise ValueError("Invalid Crossref title")
            title = " ".join(row.get("title") or [])
            doi = row.get("DOI")
            if not title or not isinstance(doi, str):
                continue
            url = "https://doi.org/" + quote(doi, safe="/()")
            abstract = html_text(row.get("abstract", ""))[1]
            text = "Publisher-deposited Crossref metadata. Full text has not been retrieved.\n"
            text += "Title: " + title + "\nDOI: " + doi
            if row.get("publisher"):
                text += "\nPublisher: " + row["publisher"]
            if abstract:
                text += "\nAbstract: " + abstract
            sources.append(
                {
                    "url": url,
                    "title": title,
                    "text": text[:PAGE_CHARACTERS],
                    "metadata_url": "https://api.crossref.org/works/" + quote(doi, safe=""),
                    "truncated": len(text) > PAGE_CHARACTERS,
                    "retrieval_kind": "scholarly_metadata",
                    "provider": "crossref",
                }
            )
        return sources
    except (ValueError, TypeError, KeyError) as error:
        raise ResearchError("Malformed Crossref metadata response") from error


def _write(path, value):
    atomic_json(path, value, ensure_ascii=False)


def fulfill(request_path, *, workspace, client=None, policy="open_workspace"):
    from .web_workspace import fulfill as workspace_research

    if policy != "open_workspace":
        raise ValueError("Unknown public research policy")
    return workspace_research(request_path, workspace=workspace, client=client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--policy", choices=["open_workspace"], default="open_workspace")
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    response = fulfill(args.request, policy=args.policy, workspace=args.workspace)
    print(json.dumps({"status": response["status"], "sources": len(response["sources"])}))


if __name__ == "__main__":
    main()
