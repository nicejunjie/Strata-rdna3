"""The connection an image URL is read through.

A chat request can name any URL, and it is this computer that opens it: without a check a page or a client could read, or map the open
ports of, this computer and its network.  So a name is resolved once, only public addresses are used, and the connection goes to the
address that was checked (a second look-up could answer differently).  Every redirect opens a new connection and is checked again.
The config's "image_url_private": true (or STRATA_IMAGE_URL_PRIVATE=1) allows the others, for pictures on a server of one's own."""
from __future__ import annotations

import ipaddress
import os
import socket

_NAT64 = ipaddress.ip_network("64:ff9b::/96")

#: The one answer for everything that can go wrong on the way: which it was would tell the sender what listens where.
UNREADABLE = "the image URL could not be read: it must lead to an image on a public http(s) address"


class PrivateAddress(OSError):
    """The URL leads to this computer or its network."""


def public(address: str) -> bool:
    """Whether an IP address is on the public internet, an IPv4 one inside an IPv6 one included."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if ip.version == 6:
        inner = ip.ipv4_mapped or ip.sixtofour or (ipaddress.ip_address(int(ip) & 0xFFFFFFFF) if ip in _NAT64 else None)
        if inner is not None:
            ip = inner
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def allowed_private(cfg: dict) -> bool:
    return cfg.get("image_url_private") is True or os.environ.get("STRATA_IMAGE_URL_PRIVATE") == "1"


def addresses(host: str, port: int, private: bool) -> list:
    """getaddrinfo's rows for `host` that may be used."""
    rows = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    rows = rows if private else [r for r in rows if public(r[4][0])]
    if not rows:
        raise PrivateAddress("not a public address")
    return rows


def connect(host: str, port: int, timeout, private: bool) -> socket.socket:
    """A connection to one of the checked addresses of `host`."""
    error: OSError | None = None
    for family, kind, proto, _name, where in addresses(host, port, private):
        s = socket.socket(family, kind, proto)
        try:
            if isinstance(timeout, (int, float)):
                s.settimeout(timeout)
            s.connect(where)
            return s
        except OSError as e:
            error = e
            s.close()
    raise error


def check_behind_proxy(host: str, private: bool) -> None:
    """With a proxy (http_proxy) it is the proxy that connects: what this computer can tell about the name is refused here.  A name only the
    proxy can look up goes through."""
    if private:
        return
    try:
        rows = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return
    if not all(public(r[4][0]) for r in rows):
        raise PrivateAddress("not a public address")
