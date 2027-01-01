"""A fake SEC with one company's recent list and older pages, and the files a client saved of them earlier."""

from __future__ import annotations

import json
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient, submission_pages

CIK = "0000320193"
LIST = f"CIK{CIK}.json"
MONTH = 30 * 24 * 60  # minutes


def page_name(number: int) -> str:
    """The SEC's file name of an older page."""
    return f"CIK{CIK}-submissions-{number:03d}.json"


PAGE_1, PAGE_2 = page_name(1), page_name(2)


def table(*days: str, form: str = "8-K", items: str = "2.02") -> dict[str, list[str]]:
    """One filing a day, whose accession number is the day."""
    return {
        "form": [form] * len(days),
        "items": [items] * len(days),
        "filingDate": list(days),
        "acceptanceDateTime": [f"{day}T12:00:00.000Z" for day in days],
        "accessionNumber": list(days),
        "primaryDocument": ["a.xml"] * len(days),
    }


def listing(recent: dict[str, list[str]], *pages: tuple[int, int | None, str]) -> dict[str, Any]:
    """A recent list with its older pages: number, count of filings (None: not given) and last day."""
    files = [{"name": page_name(number), "filingTo": to} | ({} if count is None else {"filingCount": count}) for number, count, to in pages]
    return {"filings": {"recent": recent, "files": files}}


class SecPages:
    """The SEC's answers by file name (an int is an HTTP status, a str a text), the requests it got, and a client with saved files."""

    def __init__(self, folder: Path, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.asked: list[str] = []
        self.saved = folder / "submissions"
        self.saved.mkdir(parents=True)
        self.client = SecEdgarClient("Test test@example.com", folder, min_request_interval_seconds=0.0, transport=httpx.MockTransport(self._answer))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        self.asked.append(name)
        answer = self.answers.get(name, 404)
        if isinstance(answer, int):
            return httpx.Response(answer)
        return httpx.Response(200, text=answer) if isinstance(answer, str) else httpx.Response(200, json=answer)

    def save(self, name: str, content: dict[str, Any], *, minutes_ago: float) -> None:
        """A file the client downloaded some time ago."""
        path = self.saved / name
        path.write_text(json.dumps(content))
        moment = (datetime.now(UTC) - timedelta(minutes=minutes_ago)).timestamp()
        os.utime(path, (moment, moment))

    def read(self, name: str) -> dict[str, Any]:
        """A saved file."""
        return json.loads((self.saved / name).read_text())

    def days(self, since: str = "2023-04-10") -> list[str]:
        """The filings `submission_pages` gives, repeats included."""
        pages = submission_pages(self.client, CIK, self.client.get_submissions_payload(CIK), date.fromisoformat(since))
        return [day for page in pages for day in (page["filings"]["recent"] if "filings" in page else page).get("accessionNumber", page.get("filingDate", []))]


def moved(folder: Path, *, form: str = "8-K", items: str = "2.02") -> SecPages:
    """A list saved a month ago and the pages of an hour ago: 2023-04-14 was on page 1 and is now on page 2, which the old list ends before."""

    def rows(*days: str) -> dict[str, list[str]]:
        return table(*days, form=form, items=items)

    pages = {PAGE_1: rows("2023-06-01", "2023-05-20", "2023-05-10"), PAGE_2: rows("2023-04-14", "2023-04-01")}
    sec = SecPages(folder, {LIST: listing(rows("2023-07-01"), (1, 3, "2023-06-01"), (2, 2, "2023-04-14"))} | pages)
    sec.save(LIST, listing(rows("2023-06-01", "2023-05-20"), (1, 2, "2023-05-10"), (2, 2, "2023-04-01")), minutes_ago=MONTH)
    for name, page in pages.items():
        sec.save(name, page, minutes_ago=60)
    return sec
