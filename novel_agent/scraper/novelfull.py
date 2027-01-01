from __future__ import annotations

import asyncio
import os
import re
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

from bs4 import BeautifulSoup

from novel_agent.models import ChapterContent, ChapterRef, DownloadBatchResult, NovelSearchResult

FETCH_TIMEOUT_SECONDS = 45
CONTEXTPORTAL_VENV = Path(__file__).resolve().parents[2] / "dist" / "contextportal-venv"
PRIVATE_CONTEXTPORTAL = CONTEXTPORTAL_VENV / (
    "Scripts/contextportal.exe" if os.name == "nt" else "bin/contextportal"
)

WATERMARK_PATTERNS = (
    "if you find any errors",
    "read latest chapters at novelfull",
    "visit novelfull.com",
)


def _slug_from_href(href: str) -> str:
    """Extract normalized novel slug from a NovelFull link path."""
    path = urlparse(href).path.strip("/")
    if path.endswith(".html"):
        path = path[:-5]
    return path


class NovelFullScraper:
    """Retrieve and parse NovelFull pages through the ContextPortal CLI."""

    def __init__(
        self,
        base_url: str = "https://novelfull.com",
        delay_seconds: float = 0.25,
        max_concurrency: int = 3,
        max_retries: int = 3,
        contextportal_executable: str | None = None,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.base_url = base_url.rstrip("/")
        self.delay_seconds = delay_seconds
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.contextportal_executable = contextportal_executable or str(PRIVATE_CONTEXTPORTAL)

    async def close(self) -> None:
        """Retain the scraper lifecycle interface for existing callers."""

    async def _get_html(self, url: str, params: dict[str, str] | None = None) -> str:
        target = urlparse(url)
        source = urlparse(self.base_url)
        if (target.scheme, target.netloc) != (source.scheme, source.netloc):
            raise ValueError(f"Chapter URL is outside the configured NovelFull origin: {url}")
        if params:
            url = f"{url}?{urlencode(params)}"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                result = await asyncio.to_thread(
                    subprocess.run,
                    [self.contextportal_executable, "fetch", "--format", "html", url],
                    capture_output=True,
                    encoding="utf-8",
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    timeout=FETCH_TIMEOUT_SECONDS,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"ContextPortal is missing at {self.contextportal_executable}. "
                    "Build the private CLI or set CONTEXTPORTAL_EXECUTABLE."
                ) from exc
            except subprocess.TimeoutExpired:
                last_exc = RuntimeError(f"ContextPortal timed out fetching {url}")
            else:
                output = result.stdout.strip()
                if result.returncode == 0 and output.startswith("<"):
                    return output
                error = result.stderr.strip().splitlines()
                if result.returncode == 2 and "unrecognized arguments" in result.stderr:
                    raise RuntimeError("ContextPortal must support `fetch --format html`.")
                detail = error[-1] if error else f"expected HTML (exit code {result.returncode})"
                last_exc = RuntimeError(f"ContextPortal could not fetch {url}: {detail}")
                if detail.startswith(("access_denied:", "authentication_required:")):
                    raise last_exc
            if attempt + 1 < self.max_retries and self.delay_seconds > 0:
                await asyncio.sleep(self.delay_seconds * (2**attempt))
        assert last_exc is not None
        raise last_exc

    async def search_novels(self, query: str, limit: int = 5) -> list[NovelSearchResult]:
        """Search NovelFull by keyword and return up to `limit` matched novels."""
        if limit <= 0:
            return []
        html = await self._get_html(f"{self.base_url}/search", params={"keyword": query})
        soup = BeautifulSoup(html, "lxml")
        results: list[NovelSearchResult] = []

        for row in soup.select(".list-truyen .row"):
            link = row.select_one("h3.truyen-title a")
            if not link or not link.get("href"):
                continue
            href = str(link["href"])
            title = link.get_text(strip=True)
            slug = _slug_from_href(href)
            full_url = urljoin(f"{self.base_url}/", href)
            latest_el = row.select_one(".text-info .chapter-text, .text-info a")
            latest = latest_el.get_text(strip=True) if latest_el else ""
            results.append(
                NovelSearchResult(slug=slug, title=title, url=full_url, latest_chapter=latest)
            )
            if len(results) >= limit:
                break
        return results

    def _parse_chapter_links(self, soup: BeautifulSoup, start_index: int) -> list[ChapterRef]:
        refs: list[ChapterRef] = []
        idx = start_index
        for a in soup.select("ul.list-chapter li a"):
            href = a.get("href")
            if not href:
                continue
            title = a.get_text(strip=True) or str(a.get("title", "")).strip() or f"Chapter {idx}"
            refs.append(
                ChapterRef(
                    number=idx,
                    title=title,
                    url=urljoin(f"{self.base_url}/", str(href)),
                )
            )
            idx += 1
        return refs

    def _extract_last_page(self, soup: BeautifulSoup) -> int:
        max_page = 1
        for a in soup.select("ul.pagination a"):
            href = str(a.get("href", ""))
            qs = parse_qs(urlparse(href).query)
            if "page" in qs:
                try:
                    max_page = max(max_page, int(qs["page"][0]))
                except ValueError:
                    pass
            text = a.get_text(strip=True)
            if text.isdigit():
                max_page = max(max_page, int(text))
        return max_page

    async def get_chapter_list(
        self,
        novel_slug: str,
        needed_up_to: int | None = None,
    ) -> list[ChapterRef]:
        """Fetch paginated chapter references, stopping early once `needed_up_to` chapters are collected."""
        novel_url = f"{self.base_url}/{novel_slug}.html"
        first_html = await self._get_html(novel_url, params={"page": "1"})
        first_soup = BeautifulSoup(first_html, "lxml")

        chapters = self._parse_chapter_links(first_soup, start_index=1)
        last_page = self._extract_last_page(first_soup)

        page = 2
        while page <= last_page:
            if needed_up_to is not None and len(chapters) >= needed_up_to:
                break
            if self.delay_seconds > 0:
                await asyncio.sleep(self.delay_seconds)
            html = await self._get_html(novel_url, params={"page": str(page)})
            soup = BeautifulSoup(html, "lxml")
            page_refs = self._parse_chapter_links(soup, start_index=len(chapters) + 1)
            if not page_refs:
                break
            chapters.extend(page_refs)
            page += 1

        return chapters

    async def fetch_chapter(self, chapter_ref: ChapterRef) -> ChapterContent:
        """Download and clean a single chapter's paragraphs."""
        html = await self._get_html(chapter_ref.url)
        soup = BeautifulSoup(html, "lxml")

        title_el = soup.select_one("a.chapter-title, h2, .chapter-title")
        title = title_el.get_text(strip=True) if title_el else chapter_ref.title

        container = soup.select_one("#chapter-content")
        if container is None:
            raise ValueError(f"Missing #chapter-content in {chapter_ref.url}")

        for unwanted in container.select("script, style, ins, iframe, .ads, .adsbygoogle"):
            unwanted.decompose()

        raw_paragraphs = [p.get_text(" ", strip=True) for p in container.find_all("p")]
        if not raw_paragraphs:
            text_blob = container.get_text("\n", strip=True)
            raw_paragraphs = [line.strip() for line in text_blob.splitlines() if line.strip()]

        paragraphs: list[str] = []
        for para in raw_paragraphs:
            cleaned = re.sub(r"\s+", " ", para).strip()
            if not cleaned:
                continue
            lower = cleaned.lower()
            if any(pat in lower for pat in WATERMARK_PATTERNS):
                continue
            paragraphs.append(cleaned)

        if not paragraphs:
            raise ValueError(f"Empty chapter body for {chapter_ref.url}")

        return ChapterContent(
            number=chapter_ref.number,
            title=title,
            url=chapter_ref.url,
            paragraphs=paragraphs,
        )

    async def fetch_chapters(
        self,
        novel_slug: str,
        novel_title: str,
        start_chapter: int,
        count: int,
        on_progress: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> DownloadBatchResult:
        """Download a contiguous range of chapters with bounded concurrency and partial-failure resilience."""
        end_chapter = start_chapter + count - 1
        all_refs = await self.get_chapter_list(novel_slug, needed_up_to=end_chapter)
        target_refs = [ref for ref in all_refs if start_chapter <= ref.number <= end_chapter]

        semaphore = asyncio.Semaphore(self.max_concurrency)
        succeeded: list[ChapterContent] = []
        failed: list[int] = []
        completed = 0
        total = len(target_refs)
        progress_lock = asyncio.Lock()

        async def _worker(ref: ChapterRef) -> None:
            nonlocal completed
            async with semaphore:
                if self.delay_seconds > 0:
                    await asyncio.sleep(self.delay_seconds)
                try:
                    content = await self.fetch_chapter(ref)
                    succeeded.append(content)
                except Exception:
                    failed.append(ref.number)
                finally:
                    async with progress_lock:
                        completed += 1
                        if on_progress is not None:
                            await on_progress(completed, total)

        await asyncio.gather(*(_worker(ref) for ref in target_refs))

        succeeded.sort(key=lambda c: c.number)
        failed.sort()
        return DownloadBatchResult(
            novel_slug=novel_slug,
            novel_title=novel_title,
            chapters=succeeded,
            failed_chapters=failed,
        )
