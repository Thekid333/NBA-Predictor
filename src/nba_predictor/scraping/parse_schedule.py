from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import List, NamedTuple, Optional

from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class GameLink(NamedTuple):
    game_id: str
    date: str  # ISO date string, e.g. "2025-12-07"
    boxscore_url: str


# ---------------------------------------------------------------------------
# Regex patterns and constants
# ---------------------------------------------------------------------------

# Example on the schedule page:
#   "Sunday, December 7, 2025"
DATE_RE = re.compile(
    r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+"
    r"\d{1,2},\s+\d{4}"
)

# ESPN NBA game links on schedule pages point to scoreboard/game pages, e.g.:
#   /nba/game/_/gameId/401810212/magic-knicks
GAME_LINK_RE = re.compile(r"/nba/game/_/gameId/(\d+)")

# Base URL used to construct box score links:
#   https://www.espn.com/nba/boxscore/_/gameId/<game_id>
ESPN_BASE_URL = "https://www.espn.com"
BOX_SCORE_PATH = "/nba/boxscore/_/gameId"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _looks_like_final_score(text: str) -> bool:
    """
    Heuristic to decide whether an anchor's text is a completed-game result
    as opposed to a time ("7:00 PM"), "LIVE", or "TBD".

    On the schedule page, completed games typically render as something like:
        "NY 106, ORL 100"

    So we require:
    - at least one comma, and
    - at least one digit.
    """
    text = text.strip()
    if "," not in text:
        return False
    return any(ch.isdigit() for ch in text)


def _extract_date_for_anchor(anchor: Tag) -> Optional[str]:
    """
    Walk backwards from a game anchor to find the most recent date heading.

    Assumptions about ESPN schedule structure
    ----------------------------------------
    - Each day's schedule is headed by a line like:
          "Sunday, December 7, 2025"
      somewhere above the game entries for that day.
    - The game result anchor we are examining appears *after* the relevant
      date heading in the DOM, but before the next date heading.

    Implementation detail
    ---------------------
    - We iterate over previous text nodes with `find_all_previous(string=True)`
      and apply DATE_RE to them. The first match we encounter is taken as
      that game's date.
    """
    for text_node in anchor.find_all_previous(string=True):
        text = " ".join(str(text_node).split())
        match = DATE_RE.search(text)
        if match:
            date_str = match.group(0)  # e.g. "December 7, 2025"
            try:
                dt = datetime.strptime(date_str, "%B %d, %Y")
                return dt.date().isoformat()
            except ValueError:
                # If parsing fails for some reason, keep searching.
                logger.debug("Failed to parse date string %r", date_str, exc_info=True)
                continue
    return None


def _build_boxscore_url(game_id: str) -> str:
    """
    Construct the canonical ESPN NBA box score URL from a game ID.

    Example:
        game_id = "401810212"
        -> "https://www.espn.com/nba/boxscore/_/gameId/401810212"
    """
    return f"{ESPN_BASE_URL}{BOX_SCORE_PATH}/{game_id}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_schedule_page(html: str, season: int) -> List[GameLink]:
    """
    Parse an ESPN NBA schedule page and return GameLink entries for completed games.

    Parameters
    ----------
    html : str
        Raw HTML of an ESPN NBA schedule page (league-wide schedule).
        Typically fetched from something like:
            https://www.espn.com/nba/schedule/...
    season : int
        NBA season identifier (not strictly required for parsing, but useful
        for callers to keep context; this function currently does not filter
        by season year).

    Returns
    -------
    list[GameLink]
        One GameLink per completed game discovered on the page.

    Parsing strategy and assumptions
    --------------------------------
    1. We locate candidate game links by looking for <a> tags whose href
       contains the scoreboard pattern:
           "/nba/game/_/gameId/<GAME_ID>"
       (see GAME_LINK_RE above).

    2. For *completed* games on the schedule page, ESPN typically renders
       the final score as the anchor text, e.g.:
           "NY 106, ORL 100"
       We distinguish completed games from upcoming ones by requiring that
       the anchor text:
           - contains a comma, and
           - contains at least one digit.
       This is implemented in `_looks_like_final_score`.

    3. For each such anchor, we walk backwards in the DOM to find the most
       recent date heading (e.g. "Sunday, December 7, 2025") and parse that
       into an ISO date string. See `_extract_date_for_anchor`.

    4. The ESPN box score URL is derived from the game ID using the known
       boxscore pattern:
           "https://www.espn.com/nba/boxscore/_/gameId/<GAME_ID>"

    If ESPN changes:
    ----------------
    - If the scoreboard links on the schedule page change URL pattern,
      adjust GAME_LINK_RE and/or `_build_boxscore_url`.
    - If date headings change format (e.g. a different date string),
      update DATE_RE and the datetime.strptime format string.
    - If completed games are no longer represented by anchor text like
      "TEAM 123, TEAM 110", update `_looks_like_final_score`.
    """
    soup = BeautifulSoup(html, "html.parser")

    game_links: List[GameLink] = []
    seen_ids: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"]
        match = GAME_LINK_RE.search(href)
        if not match:
            continue

        # Filter to completed games only by checking the anchor text.
        text = a.get_text(strip=True)
        if not _looks_like_final_score(text):
            continue

        game_id = match.group(1)

        # Avoid duplicates if the same game link appears multiple times.
        if game_id in seen_ids:
            continue

        game_date_iso = _extract_date_for_anchor(a)
        if game_date_iso is None:
            logger.warning(
                "Could not determine date for gameId=%s on schedule page; skipping.",
                game_id,
            )
            continue

        boxscore_url = _build_boxscore_url(game_id)
        game_links.append(GameLink(game_id=game_id, date=game_date_iso, boxscore_url=boxscore_url))
        seen_ids.add(game_id)

    return game_links
