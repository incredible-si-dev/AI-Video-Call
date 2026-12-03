from aiohttp import web

from .backend import BgeM3Backend
from .logs import setup_logging
from .server import Settings, create_app


def main() -> None:
    s = Settings.from_env()
    setup_logging(s.log_level)
    app = create_app(lambda: BgeM3Backend(s.model_path, s.device, s.fp16, s.max_seq_length), s)
    web.run_app(app, host="0.0.0.0", port=s.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
