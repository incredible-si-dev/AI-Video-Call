import pytest

from standin.config import Config, Secrets
from standin.knowledge import HashEmbedder, KnowledgeIndex


@pytest.fixture
def index(tmp_path):
    idx = KnowledgeIndex(tmp_path / "idx" / "index.sqlite", HashEmbedder())
    yield idx
    idx.close()


@pytest.fixture
def make_cfg(tmp_path):
    def make(**kw):
        cfg = Config()
        cfg.base_dir = tmp_path
        cfg.knowledge.data_dir = str(tmp_path / "data")
        cfg.secrets = Secrets(**kw)
        return cfg

    return make
