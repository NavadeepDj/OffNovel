import pytest

from novel_agent.storage.repository import StorageRepository


@pytest.mark.asyncio
async def test_storage_novel_and_active_state():
    repo = StorageRepository("sqlite:///:memory:")
    await repo.init()

    assert await repo.get_active_novel() is None

    saved = await repo.upsert_novel(
        slug="shadow-slave",
        title="Shadow Slave",
        url="https://novelfull.com/shadow-slave.html",
        last_chapter=120,
    )
    assert saved.slug == "shadow-slave"
    assert saved.last_chapter == 120

    await repo.set_active_novel("shadow-slave")
    active = await repo.get_active_novel()
    assert active is not None
    assert active.title == "Shadow Slave"

    updated = await repo.update_progress("shadow-slave", 130)
    assert updated is not None
    assert updated.last_chapter == 130

    novels = await repo.list_novels()
    assert len(novels) == 1
    assert novels[0].last_chapter == 130

    await repo.close()


@pytest.mark.asyncio
async def test_storage_pending_context_and_download_history():
    repo = StorageRepository("sqlite:///:memory:")
    await repo.init()

    await repo.set_pending_context({"kind": "disambiguate", "query": "martial"})
    ctx = await repo.get_pending_context()
    assert ctx == {"kind": "disambiguate", "query": "martial"}

    await repo.set_pending_context(None)
    assert await repo.get_pending_context() is None

    await repo.log_download("shadow-slave", 121, 130, 10, "gemini")
    history = await repo.list_downloads(limit=5)
    assert len(history) == 1
    assert history[0]["novel_slug"] == "shadow-slave"
    assert history[0]["chapter_count"] == 10
    assert history[0]["provider_used"] == "gemini"

    await repo.close()


@pytest.mark.asyncio
async def test_storage_upsert_preserves_progress_and_missing_update_returns_none():
    repo = StorageRepository("sqlite:///:memory:")
    await repo.init()

    await repo.upsert_novel(
        slug="lord-of-the-mysteries",
        title="Lord of the Mysteries",
        url="https://novelfull.com/lord-of-the-mysteries.html",
        last_chapter=50,
    )
    updated = await repo.upsert_novel(
        slug="lord-of-the-mysteries",
        title="Lord of the Mysteries (Updated)",
        url="https://novelfull.com/lord-of-the-mysteries.html",
    )
    assert updated.title == "Lord of the Mysteries (Updated)"
    assert updated.last_chapter == 50

    assert await repo.update_progress("non-existent", 10) is None
    await repo.close()
