"""The anonymised review copy must not replace ordinary text that happens to match a host-name fragment."""
import analyze_results as A


def test_reverse_dns_and_short_host_fragments_are_not_scrubbed(monkeypatch):
    monkeypatch.setattr(A.socket, "gethostname", lambda: "MacBook-Pro-9.local")
    monkeypatch.setattr(A.socket, "getfqdn", lambda: "1.0.0.127.in-addr.arpa")
    subs = A.identity_strings([])
    assert "MacBook-Pro-9.local" in subs and "MacBook-Pro-9" in subs
    assert not any(k.isdigit() or len(k) < 3 for k in subs), [k for k in subs if k.isdigit() or len(k) < 3]
    assert not any(k.endswith(".in-addr.arpa") for k in subs)
