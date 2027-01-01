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
        assert "https://fonts.googleapis.com" not in index.text

        sw = client.get("/sw.js")
        assert sw.status_code == 200
        assert "caches.open" in sw.text

        manifest = client.get("/manifest.json")
        assert manifest.status_code == 200
        assert manifest.json()["display"] == "standalone"

        db_js = client.get("/static/db.js")
        assert db_js.status_code == 200
        assert "indexedDB" in db_js.text

        app_js = client.get("/static/app.js")
        assert app_js.status_code == 200
        assert '"scroll"' in app_js.text
        assert '"visibilitychange"' in app_js.text
        assert "window.scrollY" in app_js.text
        assert "Network error:" in app_js.text
