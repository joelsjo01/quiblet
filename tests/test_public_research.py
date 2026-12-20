"""Mailbox provenance, free search semantics and public-only retrieval boundaries."""

import socket

import pytest

from quiblet import public_research as research


def response(url="https://example.org/paper", body=b"hello", mime="text/plain", status=200, **headers):
    return research.HTTPResult(url, status, {"content-type": mime, **headers}, body, "93.184.216.34")


class FakeHTTP(research.PublicHTTP):
    def __init__(self, replies):
        super().__init__()
        self.replies, self.urls = list(replies), []

    def _request(self, url):
        self.urls.append(url)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        item.url = url
        return item


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://example.org/",
        "ftp://example.org/",
        "https://localhost/",
        "https://localhost./",
        "https://host.local/x",
        "https://host.internal/x",
        "https://127.0.0.1/",
        "https://10.0.0.1/",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/",
        "https://[fc00::1]/",
        "https://[::ffff:127.0.0.1]/",
        "https://224.0.0.1/",
        "https://user:pass@example.org/",
        "https://user@example.org/",
        "https://example.org:8443/",
        "https://example.org:bad/",
        "https://example.org/\r\nAuthorization: secret",
        "https://example.org\\@localhost/",
        "https://%31%32%37.0.0.1/",
    ],
)
def test_local_or_credentialed_urls_are_rejected(url):
    with pytest.raises(research.ResearchError):
        research.public_url(url)


def test_url_normalization_preserves_query_and_encodes_unicode():
    assert (
        research.public_url("https://EXAMPLE.org:443/päper?x=hello%20world#section")
        == "https://example.org/p%C3%A4per?x=hello%20world"
    )


@pytest.mark.parametrize(
    "addresses", [["127.0.0.1"], ["93.184.216.34", "10.0.0.2"], ["::ffff:127.0.0.1"], [], ["100.64.0.1"]]
)
def test_all_dns_answers_must_be_public(addresses):
    def resolve(*args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 443)) for a in addresses]

    with pytest.raises(research.ResearchError):
        research.public_addresses("example.org", resolve)


def test_dns_public_addresses_preserve_order_without_duplicates():
    def resolve(host, port, **kwargs):
        assert (host, port, kwargs) == ("example.org", 443, {"type": socket.SOCK_STREAM})
        return [(2, 1, 6, "", (a, 443)) for a in ["93.184.216.34", "1.1.1.1", "93.184.216.34"]]

    assert research.public_addresses("example.org", resolve) == ["93.184.216.34", "1.1.1.1"]


def test_redirects_are_revalidated_and_private_redirect_never_requested():
    client = FakeHTTP([response(status=302, location="https://127.0.0.1/private")])
    with pytest.raises(research.ResearchError):
        client.fetch("https://example.org/start")
    assert client.urls == ["https://example.org/start"]
    assert len(client.history) == len(client.attempts) == 1


def test_relative_redirect_and_cycle_fail_without_blind_following():
    client = FakeHTTP([response(status=302, location="/next"), response(status=301, location="/start")])
    with pytest.raises(research.ResearchError, match="cycle"):
        client.fetch("https://example.org/start")
    assert client.urls == ["https://example.org/start", "https://example.org/next"]


def test_transport_connects_only_to_checked_address_with_original_tls_host(monkeypatch):
    seen = {}

    class Socket:
        def do_handshake(self):
            seen["handshake"] = True

        def getpeername(self):
            return ("93.184.216.34", 443)

        def close(self):
            pass

        def shutdown(self, how):
            pass

    class Context:
        def wrap_socket(self, raw, *, server_hostname, do_handshake_on_connect):
            seen["tls_host"] = server_hostname
            assert do_handshake_on_connect is False
            return raw

    class Response:
        status = 200

        def getheaders(self):
            return [("Content-Type", "text/plain")]

        def read(self, limit):
            seen["read_limit"] = limit
            return b"text"

    class Connection:
        def __init__(self, host, **kwargs):
            seen["http_host"] = host

        def request(self, method, path, headers):
            seen.update(method=method, path=path, headers=headers)

        def getresponse(self):
            return Response()

        def close(self):
            pass

    def connect(address, timeout):
        seen["connection_address"] = address
        return Socket()

    monkeypatch.setattr(research.socket, "create_connection", connect)
    monkeypatch.setattr(research.ssl, "create_default_context", lambda: Context())
    monkeypatch.setattr(research.http.client, "HTTPSConnection", Connection)

    def resolver(*args, **kwargs):
        return [(2, 1, 6, "", ("93.184.216.34", 443))]

    client = research.PublicHTTP(resolver=resolver)
    result = client.fetch("https://example.org/source?q=1")
    assert result.body == b"text"
    assert seen["connection_address"] == ("93.184.216.34", 443)
    assert seen["tls_host"] == seen["http_host"] == "example.org"
    assert seen["path"] == "/source?q=1" and seen["method"] == "GET"
    assert "Authorization" not in seen["headers"] and "Cookie" not in seen["headers"]
    assert seen["headers"]["Accept-Encoding"] == "identity"
    assert seen["read_limit"] == research.MAX_BODY_BYTES + 1
