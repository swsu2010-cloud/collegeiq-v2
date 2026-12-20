"""Fetch only allowlisted department pages, sequentially within each origin."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser
from urllib.error import HTTPError
import time

from ..sources import CACHE, PROGRAMS
from .download import fetch, USER_AGENT


def program_path(school, code):
    suffix = "-transfer" if (school, code) == ("ucla", "30.7001") else ""
    return CACHE / f"{school}-{code}{suffix}.html"


def fetch_group(group):
    root, targets = group
    policy = RobotFileParser()
    try:
        try:
            policy.parse(fetch(root + "/robots.txt").splitlines())
        except HTTPError as exc:
            if exc.code != 404:
                raise
            policy.parse([])
    except (ValueError, OSError) as exc:
        print(root, "robots:", exc, flush=True)
        return len(targets)
    failures = 0
    for path, url in targets:
        try:
            if not policy.can_fetch(USER_AGENT, url):
                raise ValueError("Disallowed by robots.txt")
            time.sleep(max(1, policy.crawl_delay(USER_AGENT) or 0))
            html = fetch(url)
            if "<body" not in html.lower():
                raise ValueError("Missing HTML body")
            path.write_text(html, encoding="utf-8")
            print(path.name, len(html), flush=True)
        except (ValueError, OSError) as exc:
            failures += 1
            print(url, exc, flush=True)
    return failures


def download_programs(schools=None, refresh=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for school in schools or PROGRAMS:
        for code, page in PROGRAMS[school].items():
            path = program_path(school, code)
            if refresh or not path.exists():
                url = page["url"]
                groups["https://" + urlsplit(url).netloc].append((path, url))
    with ThreadPoolExecutor(max_workers=5) as pool:
        failures = sum(pool.map(fetch_group, groups.items()))
    if failures:
        raise ValueError(f"{failures} pages did not download")


if __name__ == "__main__":
    download_programs()
