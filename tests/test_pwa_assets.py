from fastapi.testclient import TestClient

from novel_agent.config import load_settings
from novel_agent.storage.repository import StorageRepository
from novel_agent.web.app import create_app


def test_pwa_shell_and_offline_assets_served():
    settings = load_settings(env={"APP_PASSCODE": ""})
    app = create_app(settings=settings, storage=StorageRepository("sqlite:///:memory:"))

    with TestClient(app) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert "Novel Voice Reader" in index.text
        assert 'class="theme-light"' in index.text
        assert "toggle-chapters-top" in index.text
        assert "scroll-top-btn" in index.text
        assert "https://fonts.googleapis.com" not in index.text

        css = client.get("/static/styles.css")
        assert css.status_code == 200
        assert "#f4f4f4" in css.text
        assert "#699f00" in css.text
        assert "#5cb85c" in css.text
        assert ".reader-body.font-serif" in css.text

        sw = client.get("/sw.js")
        assert sw.status_code == 200
        assert "caches.open" in sw.text
        assert "novel-voice-reader-v3" in sw.text

        manifest = client.get("/manifest.json")
        assert manifest.status_code == 200
        assert manifest.json()["display"] == "standalone"

        db_js = client.get("/static/db.js")
        assert db_js.status_code == 200
        assert "indexedDB" in db_js.text
        assert 'theme: "light"' in db_js.text
        assert 'fontFamily: "sans"' in db_js.text

        app_js = client.get("/static/app.js")
        assert app_js.status_code == 200
        assert '"scroll"' in app_js.text
        assert '"visibilitychange"' in app_js.text
        assert "window.scrollY" in app_js.text
        assert "Network error:" in app_js.text
        assert "font-serif" in app_js.text
