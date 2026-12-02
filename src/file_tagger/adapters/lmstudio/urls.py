import ipaddress
from urllib.parse import urlsplit


DEFAULT_LM_STUDIO_BASE_URL = "http://localhost:1235/v1"

LEGACY_LM_STUDIO_BASE_URLS = frozenset({
    "http://127.0.0.1:1234",
    "http://127.0.0.1:1234/",
    "http://127.0.0.1:1234/v1",
    "http://127.0.0.1:1234/v1/",
    "http://localhost:1234",
    "http://localhost:1234/",
    "http://localhost:1234/v1",
    "http://localhost:1234/v1/",
})


def validate_lmstudio_base_url(base_url: str) -> str:
    if not isinstance(base_url, str):
        raise ValueError("LM Studio base URL must be an HTTP loopback origin.")

    value = base_url.strip()
    if not value:
        raise ValueError("LM Studio base URL must be an HTTP loopback origin.")

    try:
        parsed = urlsplit(value)
        port = parsed.port
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "LM Studio base URL must be an HTTP loopback origin."
        ) from exc

    if parsed.scheme.lower() != "http":
        raise ValueError("LM Studio base URL must use HTTP.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("LM Studio base URL must not include credentials.")
    if parsed.path not in ("", "/", "/v1", "/v1/"):
        raise ValueError("LM Studio base URL must not include a path.")
    if parsed.query or parsed.fragment:
        raise ValueError("LM Studio base URL must not include a query or fragment.")
    if port is None:
        raise ValueError("LM Studio base URL must include a valid port.")
    if not 1 <= port <= 65535:
        raise ValueError("LM Studio base URL contains an invalid port.")

    host = parsed.hostname
    if host is None:
        raise ValueError("LM Studio base URL must include a loopback host.")

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        normalized_host = host.rstrip(".").lower()
        if normalized_host not in ("localhost",):
            raise ValueError(
                "LM Studio base URL must resolve only to localhost or a loopback IP."
            )
        origin_host = normalized_host
    else:
        if not address.is_loopback:
            raise ValueError(
                "LM Studio base URL must resolve only to localhost or a loopback IP."
            )
        origin_host = f"[{address.compressed}]" if address.version == 6 else address.compressed

    origin = f"http://{origin_host}"
    if port is not None:
        origin = f"{origin}:{port}"
    if parsed.path in ("", "/"):
        return origin
    return f"{origin}/v1"
