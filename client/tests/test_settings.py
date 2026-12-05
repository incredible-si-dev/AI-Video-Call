import pytest

from standin_client.settings import (
    SettingsError, load_settings, parse_env_file, read_env, settings_from_env,
)

GOOD = {"STANDIN_SERVER_URL": "https://203.0.113.7", "STANDIN_API_TOKEN": "tok-123"}


def test_parse_env_file(tmp_path):
    p = tmp_path / ".env"
    p.write_text(
        "# comment\n\nA=1\nexport B = two\nC='quoted # not a comment'\nD=\"x y\"\nE=plain # trailing\nnoequals\n",
        encoding="utf-8",
    )
    assert parse_env_file(p) == {"A": "1", "B": "two", "C": "quoted # not a comment", "D": "x y", "E": "plain"}
    assert parse_env_file(tmp_path / "missing") == {}


def test_environment_wins_over_file(tmp_path):
    p = tmp_path / ".env"
    p.write_text("STANDIN_SERVER_URL=https://file.example\nSTANDIN_API_TOKEN=from-file\n", encoding="utf-8")
    s = load_settings(p, {"STANDIN_API_TOKEN": "from-env"})
    assert s.api_token == "from-env" and s.server_url == "https://file.example"


def test_loads_all_variables(tmp_path):
    ca = tmp_path / "ca.pem"
    ca.write_text("x")
    s = settings_from_env({
        **GOOD, "STANDIN_TLS_CA": str(ca), "TURN_URL": "turn:203.0.113.7:3478",
        "TURN_USERNAME": "u", "TURN_PASSWORD": "p", "PC_AGENT_TOKEN": "agent",
    })
    assert s.tls_ca == str(ca) and s.turn_url == "turn:203.0.113.7:3478"
    assert (s.turn_username, s.turn_password, s.agent_token) == ("u", "p", "agent")


@pytest.mark.parametrize("drop", ["STANDIN_SERVER_URL", "STANDIN_API_TOKEN"])
def test_missing_values_refused(drop):
    env = {k: v for k, v in GOOD.items() if k != drop}
    with pytest.raises(SettingsError, match=drop):
        settings_from_env(env)
    with pytest.raises(SettingsError, match=drop):
        settings_from_env({**env, drop: "   "})


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080", "http://localhost:8080", "https://standin.example.com/"])
def test_allowed_urls(url):
    s = settings_from_env({**GOOD, "STANDIN_SERVER_URL": url})
    assert not s.server_url.endswith("/")


@pytest.mark.parametrize(
    "url",
    ["http://203.0.113.7", "http://standin.example.com", "http://100.64.0.10:8080", "ftp://x", "203.0.113.7",
     "https://user:pw@host", "https://host/api", "https://host?x=1"],
)
def test_refused_urls(url):
    with pytest.raises(SettingsError):
        settings_from_env({**GOOD, "STANDIN_SERVER_URL": url})


def test_bad_ca_and_turn_refused(tmp_path):
    with pytest.raises(SettingsError, match="STANDIN_TLS_CA"):
        settings_from_env({**GOOD, "STANDIN_TLS_CA": str(tmp_path / "nope.pem")})
    with pytest.raises(SettingsError, match="TURN_URL"):
        settings_from_env({**GOOD, "TURN_URL": "http://x"})


def test_token_never_in_repr_or_host():
    s = settings_from_env({**GOOD, "TURN_PASSWORD": "turn-pw", "PC_AGENT_TOKEN": "agent-tok"})
    text = repr(s) + str(s) + s.server_host
    for secret in ("tok-123", "turn-pw", "agent-tok"):
        assert secret not in text
    assert s.server_host == "203.0.113.7"
    assert settings_from_env({**GOOD, "STANDIN_SERVER_URL": "http://127.0.0.1:8080"}).server_host == "127.0.0.1:8080"


def test_ssl_context_only_for_https():
    assert settings_from_env({**GOOD, "STANDIN_SERVER_URL": "http://localhost:1"}).ssl_context() is None
    ctx = settings_from_env(GOOD).ssl_context()
    import ssl
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname


def test_read_env_default_does_not_crash(tmp_path):
    assert read_env(tmp_path / "none", {"A": "1", "B": ""}) == {"A": "1"}
