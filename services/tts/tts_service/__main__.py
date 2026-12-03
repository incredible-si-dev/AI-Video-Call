from aiohttp import web

from .logs import setup_logging
from .server import Settings, create_app


def build_backend(s: Settings):
    from .backend import KokoroBackend, PiperBackend, TTSBackend

    enabled = {e.strip() for e in s.enabled_engines.split(",") if e.strip()}
    kokoro = KokoroBackend(s.kokoro_dir, s.device, s.kokoro_voice) if "kokoro" in enabled else None
    piper = PiperBackend(s.piper_dir, s.piper_voice, use_cuda=False) if "piper" in enabled else None
    return TTSBackend(kokoro, piper, s.default_engine)


def main() -> None:
    s = Settings.from_env()
    setup_logging(s.log_level)
    app = create_app(lambda: build_backend(s), s)
    web.run_app(app, host="0.0.0.0", port=s.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
