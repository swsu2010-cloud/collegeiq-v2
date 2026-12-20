import ssl
import truststore
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from ..sources import CACHE, PAGES, html_path

USER_AGENT = "CollegeIQ/0.1"


def fetch(url):
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=25, context=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)) as response:
        if urlsplit(response.url).netloc != urlsplit(url).netloc:
            raise ValueError(f"Unexpected redirect for {url}")
        return response.read().decode(response.headers.get_content_charset() or "utf-8")


def download(refresh=False, schools=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    policies = {}
    failures = []
    for school in schools or PAGES:
        for topic, url in PAGES[school].items():
            path = html_path(school, topic)
            if path.exists() and not refresh:
                continue
            root = "https://" + urlsplit(url).netloc
            try:
                if root not in policies:
                    policy = RobotFileParser()
                    try:
                        rules = fetch(root + "/robots.txt")
                    except HTTPError as exc:
                        if exc.code != 404:
                            raise
                        rules = ""
                    policy.parse(rules.splitlines())
                    policies[root] = policy
                policy = policies[root]
                if not policy.can_fetch(USER_AGENT, url):
                    raise ValueError("Disallowed by robots.txt")
                time.sleep(max(1, policy.crawl_delay(USER_AGENT) or 0))
                html = fetch(url)
                if "<body" not in html.lower():
                    raise ValueError("Missing HTML body")
                path.write_text(html, encoding="utf-8")
                print(path.name, len(html), flush=True)
            except (OSError, ValueError) as exc:
                print(url, str(exc), flush=True)
                failures.append(url)
    if failures:
        raise ValueError(f"Failed to fetch {len(failures)} sources")


if __name__ == "__main__":
    download()
