import importlib
import os


def test_dotenv_is_loaded_before_settings(tmp_path, monkeypatch):
    import supportagent.config as c
    (c.ROOT / ".env").write_text("GEMINI_MODEL=from-dotenv-test\n")
    try:
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        importlib.reload(c)
        assert c.GEMINI_MODEL == "from-dotenv-test"
    finally:
        (c.ROOT / ".env").unlink()
        os.environ.pop("GEMINI_MODEL", None)
        importlib.reload(c)
