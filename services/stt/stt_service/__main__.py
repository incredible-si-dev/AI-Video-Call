from aiohttp import web

from .backend import WhisperBackend
from .logs import setup_logging
from .server import Settings, create_app


def main() -> None:
    s = Settings.from_env()
    setup_logging(s.log_level)
    app = create_app(lambda: WhisperBackend(s.model_path, s.device, s.compute_type), s)
    web.run_app(app, host="0.0.0.0", port=s.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
