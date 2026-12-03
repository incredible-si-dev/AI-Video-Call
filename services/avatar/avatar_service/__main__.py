from aiohttp import web

from .logs import setup_logging
from .server import Settings, create_app


def build_backend(s: Settings):
    if s.backend == "fake":
        from .backend import FakeBackend

        return FakeBackend()
    if s.backend == "musetalk":
        from .backend import MuseTalkBackend

        return MuseTalkBackend(s)
    raise ValueError(f"AVATAR_BACKEND must be 'musetalk' or 'fake', got {s.backend!r}")


def main() -> None:
    s = Settings.from_env()
    setup_logging(s.log_level)
    app = create_app(lambda: build_backend(s), s)
    web.run_app(app, host="0.0.0.0", port=s.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
