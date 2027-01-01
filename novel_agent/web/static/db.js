const DB_NAME = "novel_voice_offline_db";
const DB_VERSION = 1;

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains("novels")) {
        db.createObjectStore("novels", { keyPath: "slug" });
      }
      if (!db.objectStoreNames.contains("chapters")) {
        const store = db.createObjectStore("chapters", { keyPath: "key" });
        store.createIndex("by_slug", "slug", { unique: false });
      }
      if (!db.objectStoreNames.contains("settings")) {
        db.createObjectStore("settings", { keyPath: "id" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveNovelAndChapters(novel, chapters) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(["novels", "chapters"], "readwrite");
    const novelStore = tx.objectStore("novels");
    const chapterStore = tx.objectStore("chapters");
    const now = new Date().toISOString();

    novelStore.put({
      slug: novel.slug,
      title: novel.title,
      lastReadChapter: novel.last_chapter || (chapters[0]?.number ?? 1),
      updatedAt: now,
    });

    for (const ch of chapters) {
      chapterStore.put({
        key: `${novel.slug}:${ch.number}`,
        slug: novel.slug,
        number: ch.number,
        title: ch.title,
        paragraphs: ch.paragraphs,
        downloadedAt: now,
      });
    }

    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function listOfflineNovels() {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(["novels", "chapters"], "readonly");
    const novelsReq = tx.objectStore("novels").getAll();
    const chaptersReq = tx.objectStore("chapters").getAll();
    tx.oncomplete = () => {
      const counts = {};
      for (const ch of chaptersReq.result) {
        if (!counts[ch.slug]) counts[ch.slug] = [];
        counts[ch.slug].push(ch.number);
      }
      const list = novelsReq.result.map((n) => {
        const nums = (counts[n.slug] || []).sort((a, b) => a - b);
        return {
          ...n,
          chapterCount: nums.length,
          minChapter: nums[0] ?? null,
          maxChapter: nums[nums.length - 1] ?? null,
        };
      });
      list.sort((a, b) => (b.updatedAt || "").localeCompare(a.updatedAt || ""));
      resolve(list);
    };
    tx.onerror = () => reject(tx.error);
  });
}

export async function getChaptersForNovel(slug) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("chapters", "readonly");
    const idx = tx.objectStore("chapters").index("by_slug");
    const req = idx.getAll(slug);
    req.onsuccess = () => {
      const chapters = req.result.sort((a, b) => a.number - b.number);
      resolve(chapters);
    };
    req.onerror = () => reject(req.error);
  });
}

export async function deleteOfflineNovel(slug) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(["novels", "chapters"], "readwrite");
    tx.objectStore("novels").delete(slug);
    const idx = tx.objectStore("chapters").index("by_slug");
    const req = idx.getAllKeys(slug);
    req.onsuccess = () => {
      const store = tx.objectStore("chapters");
      for (const key of req.result) store.delete(key);
    };
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function loadReaderSettings() {
  const db = await openDB();
  return new Promise((resolve) => {
    const tx = db.transaction("settings", "readonly");
    const req = tx.objectStore("settings").get("reader");
    req.onsuccess = () => {
      resolve(
        req.result || {
          id: "reader",
          theme: "dark",
          fontSize: 18,
          fontFamily: "serif",
          lineHeight: 1.75,
          positions: {},
        }
      );
    };
    req.onerror = () =>
      resolve({ id: "reader", theme: "dark", fontSize: 18, fontFamily: "serif", lineHeight: 1.75, positions: {} });
  });
}

export async function saveReaderSettings(settings) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("settings", "readwrite");
    tx.objectStore("settings").put({ ...settings, id: "reader" });
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}
