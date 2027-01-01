import httpx
import pytest
import respx

from novel_agent.models import ChapterRef
from novel_agent.scraper.novelfull import NovelFullScraper

SEARCH_HTML = """
<html><body>
  <div class="list-truyen">
    <div class="row">
      <h3 class="truyen-title"><a href="/shadow-slave.html">Shadow Slave</a></h3>
      <div class="text-info"><a href="/shadow-slave/chapter-1800.html"><span class="chapter-text">Chapter 1800</span></a></div>
    </div>
    <div class="row">
      <h3 class="truyen-title"><a href="/shadow-hack.html">Shadow Hack</a></h3>
      <div class="text-info"><a href="/shadow-hack/chapter-200.html"><span class="chapter-text">Chapter 200</span></a></div>
    </div>
  </div>
</body></html>
"""

NOVEL_PAGE_1_HTML = """
<html><body>
  <ul class="list-chapter">
    <li><a href="/shadow-slave/chapter-1-nightmare.html" title="Chapter 1: Nightmare">Chapter 1: Nightmare</a></li>
    <li><a href="/shadow-slave/chapter-2-awakening.html" title="Chapter 2: Awakening">Chapter 2: Awakening</a></li>
  </ul>
  <ul class="pagination">
    <li class="active"><a href="/shadow-slave.html?page=1">1</a></li>
    <li><a href="/shadow-slave.html?page=2">2</a></li>
  </ul>
</body></html>
"""

NOVEL_PAGE_2_HTML = """
<html><body>
  <ul class="list-chapter">
    <li><a href="/shadow-slave/chapter-3-first-trial.html" title="Chapter 3: First Trial">Chapter 3: First Trial</a></li>
  </ul>
</body></html>
"""

CHAPTER_HTML = """
<html><body>
  <a class="chapter-title" title="Chapter 1: Nightmare">Chapter 1: Nightmare</a>
  <div id="chapter-content">
    <script>alert('ad')</script>
    <div class="ads">Buy stuff</div>
    <p>Sunny woke up in the cold dark.</p>
    <p>If you find any errors, please let us know.</p>
    <p>The spell whispered softly in his ear.</p>
  </div>
</body></html>
"""


@pytest.mark.asyncio
@respx.mock
async def test_search_novels():
    respx.get("https://novelfull.com/search", params={"keyword": "shadow"}).mock(
        return_value=httpx.Response(200, text=SEARCH_HTML)
    )
    scraper = NovelFullScraper(delay_seconds=0)
    results = await scraper.search_novels("shadow", limit=5)
    await scraper.close()

    assert len(results) == 2
    assert results[0].slug == "shadow-slave"
    assert results[0].title == "Shadow Slave"
    assert results[0].url == "https://novelfull.com/shadow-slave.html"
    assert results[0].latest_chapter == "Chapter 1800"


@pytest.mark.asyncio
@respx.mock
async def test_fetch_chapters_paginated_and_partial_failure():
    respx.get("https://novelfull.com/shadow-slave.html", params={"page": "1"}).mock(
        return_value=httpx.Response(200, text=NOVEL_PAGE_1_HTML)
    )
    respx.get("https://novelfull.com/shadow-slave.html", params={"page": "2"}).mock(
        return_value=httpx.Response(200, text=NOVEL_PAGE_2_HTML)
    )
    respx.get("https://novelfull.com/shadow-slave/chapter-1-nightmare.html").mock(
        return_value=httpx.Response(200, text=CHAPTER_HTML)
    )
    respx.get("https://novelfull.com/shadow-slave/chapter-2-awakening.html").mock(
        return_value=httpx.Response(503, text="Service Unavailable")
    )
    respx.get("https://novelfull.com/shadow-slave/chapter-3-first-trial.html").mock(
        return_value=httpx.Response(200, text=CHAPTER_HTML.replace("Chapter 1: Nightmare", "Chapter 3: First Trial"))
    )

    progress_calls: list[tuple[int, int]] = []

    async def on_progress(done: int, total: int) -> None:
        progress_calls.append((done, total))

    scraper = NovelFullScraper(delay_seconds=0, max_retries=2)
    batch = await scraper.fetch_chapters(
        novel_slug="shadow-slave",
        novel_title="Shadow Slave",
        start_chapter=1,
        count=3,
        on_progress=on_progress,
    )
    await scraper.close()

    assert [c.number for c in batch.chapters] == [1, 3]
    assert batch.failed_chapters == [2]
    assert batch.chapters[0].paragraphs == [
        "Sunny woke up in the cold dark.",
        "The spell whispered softly in his ear.",
    ]
    assert len(progress_calls) == 3


@pytest.mark.asyncio
@respx.mock
async def test_get_chapter_list_stops_early_and_search_respects_limit():
    respx.get("https://novelfull.com/search", params={"keyword": "shadow"}).mock(
        return_value=httpx.Response(200, text=SEARCH_HTML)
    )
    page_1_route = respx.get("https://novelfull.com/shadow-slave.html", params={"page": "1"}).mock(
        return_value=httpx.Response(200, text=NOVEL_PAGE_1_HTML)
    )
    page_2_route = respx.get("https://novelfull.com/shadow-slave.html", params={"page": "2"}).mock(
        return_value=httpx.Response(200, text=NOVEL_PAGE_2_HTML)
    )

    scraper = NovelFullScraper(delay_seconds=0)
    limited = await scraper.search_novels("shadow", limit=1)
    refs = await scraper.get_chapter_list("shadow-slave", needed_up_to=2)
    await scraper.close()

    assert len(limited) == 1
    assert limited[0].slug == "shadow-slave"
    assert [r.number for r in refs] == [1, 2]
    assert page_1_route.call_count == 1
    assert page_2_route.call_count == 0


@pytest.mark.asyncio
@respx.mock
async def test_fetch_chapter_retries_transient_error_and_rejects_missing_content():
    retry_route = respx.get("https://novelfull.com/shadow-slave/chapter-1-nightmare.html").mock(
        side_effect=[
            httpx.Response(502, text="Bad Gateway"),
            httpx.Response(200, text=CHAPTER_HTML),
        ]
    )
    respx.get("https://novelfull.com/shadow-slave/chapter-missing.html").mock(
        return_value=httpx.Response(200, text="<html><body><p>No container</p></body></html>")
    )

    scraper = NovelFullScraper(delay_seconds=0, max_retries=2)
    content = await scraper.fetch_chapter(
        ChapterRef(
            number=1,
            title="Chapter 1: Nightmare",
            url="https://novelfull.com/shadow-slave/chapter-1-nightmare.html",
        )
    )
    assert content.title == "Chapter 1: Nightmare"
    assert retry_route.call_count == 2

    with pytest.raises(ValueError, match="#chapter-content"):
        await scraper.fetch_chapter(
            ChapterRef(
                number=99,
                title="Chapter 99",
                url="https://novelfull.com/shadow-slave/chapter-missing.html",
            )
        )
    await scraper.close()
