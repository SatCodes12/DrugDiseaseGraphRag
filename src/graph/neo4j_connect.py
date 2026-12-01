"""One place to open a Neo4j driver.

Neo4j Aura's certificate chain (issued by SSL.com) does not verify against the CA store of the uv-managed Python on
Windows ("self-signed certificate in certificate chain"), while the certifi bundle and the Windows store both verify it.
For ``neo4j+s://`` / ``bolt+s://`` URIs the driver is therefore opened as the equivalent encrypted ``neo4j://`` /
``bolt://`` connection that trusts the certifi bundle: same encryption, full certificate and hostname verification,
only the trust store differs. Other schemes (plain, ``+ssc``) are passed through unchanged.
"""

from __future__ import annotations

from neo4j import GraphDatabase, TrustCustomCAs, TrustSystemCAs


def _trust():
    try:
        import certifi
    except ImportError:  # fall back to the system store
        return TrustSystemCAs()
    return TrustCustomCAs(certifi.where())


def make_driver(uri: str, username: str, password: str, **config):
    scheme, sep, rest = uri.partition("://")
    if sep and scheme in ("neo4j+s", "bolt+s"):
        return GraphDatabase.driver(
            f"{scheme.split('+')[0]}://{rest}", auth=(username, password), encrypted=True, trusted_certificates=_trust(), **config
        )
    return GraphDatabase.driver(uri, auth=(username, password), **config)
