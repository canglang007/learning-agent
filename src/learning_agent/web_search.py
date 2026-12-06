"""可选外部联网搜索，默认关闭，支持 Tavily API 与 DuckDuckGo 免费回退。"""

from __future__ import annotations

import html
import re
from urllib.parse import parse_qs, unquote, urlparse

import httpx


class WebSearchError(Exception):
    pass


_DDG_RESULT_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>.*?'
    r'(?:<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|'
    r'<div[^>]+class="result__snippet"[^>]*>(.*?)</div>)',
    re.DOTALL | re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_html(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG_RE.sub("", text))).strip()


def _unwrap_ddg_url(href: str) -> str:
    href = html.unescape(href)
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        uddg = parse_qs(parsed.query).get("uddg")
        if uddg:
            return unquote(uddg[0])
    return href


def parse_duckduckgo_html(body: str, max_results: int = 5) -> list[dict[str, str]]:
    results = []
    for match in _DDG_RESULT_RE.finditer(body):
        url = _unwrap_ddg_url(match.group(1))
        title = _clean_html(match.group(2))
        snippet = _clean_html(match.group(3) or match.group(4) or "")
        if not title or not url:
            continue
        results.append({"title": title, "url": url, "snippet": snippet[:500]})
        if len(results) >= max_results:
            break
    return results


def search_web(
    query: str,
    *,
    provider: str = "duckduckgo",
    api_key: str = "",
    max_results: int = 5,
    timeout: float = 10.0,
) -> list[dict[str, str]]:
    """执行外部网页搜索，失败时抛出 WebSearchError，绝不静默伪造结果。"""
    query = query.strip()
    if not query:
        raise WebSearchError("搜索词不能为空")
    limit = max(1, min(int(max_results), 5))
    try:
        if provider == "tavily" or (provider == "auto" and api_key):
            if not api_key:
                raise WebSearchError("未配置 LA_WEB_SEARCH_API_KEY，无法调用 Tavily 搜索")
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": api_key,
                        "query": query,
                        "max_results": limit,
                        "search_depth": "basic",
                    },
                )
                response.raise_for_status()
                data = response.json()
            return [
                {
                    "title": str(item.get("title") or "").strip(),
                    "url": str(item.get("url") or "").strip(),
                    "snippet": str(item.get("content") or "").strip()[:500],
                }
                for item in (data.get("results") or [])[:limit]
                if item.get("url")
            ]

        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; LearningAgent/1.0)"},
        ) as client:
            response = client.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query},
            )
            response.raise_for_status()
        return parse_duckduckgo_html(response.text, max_results=limit)
    except WebSearchError:
        raise
    except Exception as error:
        raise WebSearchError(f"外部搜索请求失败：{type(error).__name__}: {error}") from error
