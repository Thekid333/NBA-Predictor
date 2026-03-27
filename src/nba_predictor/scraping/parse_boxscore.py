from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, Tuple

from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Regular expressions for parsing from ESPN's HTML
# ---------------------------------------------------------------------------

# Example date string on the page (inside "Game Information"):
#   "8:30 PM, June 17, 2024 Coverage: ABC"
DATE_RE = re.compile(
    r"\b("
    r"January|February|March|April|May|June|July|August|September|October|November|December"
    r")\s+\d{1,2},\s+\d{4}\b"
)

# Team totals pattern extracted from the "team" line at the bottom of each
# team box score table. For example (single team):
#
#   88 35-78 11-37 7-13 35 18 13 4 4 7 28 20 45% 30% 54%
#
# i.e.:
#   PTS  FG     3PT    FT    REB AST TO STL BLK OREB DREB PF FG% 3P% FT%
#
# We match:
#   pts,
#   fgm-fga,
#   3pm-3pa,
#   ftm-fta,
#   reb, ast, tov, stl, blk, oreb, dreb, pf,
#   fg_pct, 3p_pct, ft_pct.
TOTALS_RE = re.compile(
    r"(\d+)\s+"  # pts
    r"(\d+)-(\d+)\s+"  # fg: made-attempts
    r"(\d+)-(\d+)\s+"  # 3pt: made-attempts
    r"(\d+)-(\d+)\s+"  # ft: made-attempts
    r"(\d+)\s+"  # reb
    r"(\d+)\s+"  # ast
    r"(\d+)\s+"  # tov
    r"(\d+)\s+"  # stl
    r"(\d+)\s+"  # blk
    r"(\d+)\s+"  # oreb
    r"(\d+)\s+"  # dreb
    r"(\d+)\s+"  # pf
    r"(\d+(?:\.\d+)?)%\s+"  # fg_pct
    r"(\d+(?:\.\d+)?)%\s+"  # 3p_pct
    r"(\d+(?:\.\d+)?)%"  # ft_pct
)

# Used to split the page title into away/home team names.
TEAM_TITLE_SPLIT_RE = re.compile(r"\s+@\s+|\s+vs\.?\s+", re.IGNORECASE)


def _extract_team_names(soup: BeautifulSoup) -> Tuple[str, str]:
    """
    Extract away and home team names from the page title/header.

    Assumptions about ESPN structure
    --------------------------------
    - There is an <h1> element whose text looks like:
        "Dallas Mavericks @ Boston Celtics"
      or
        "Eastern Conf All-Stars vs Western Conf All-Stars"
    - If this fails, we fall back to scanning text lines for the first
      line containing '@' or 'vs'.
    """
    # Primary path: use the top-level H1
    header = soup.find("h1")
    if header is not None:
        title_text = " ".join(header.stripped_strings)
        parts = TEAM_TITLE_SPLIT_RE.split(title_text)
        if len(parts) == 2:
            away, home = (p.strip() for p in parts)
            if away and home:
                return away, home

    # Fallback: scan lines of plain text for a title-like line
    text_lines = soup.get_text("\n").splitlines()
    for line in text_lines:
        line = line.strip()
        if not line:
            continue
        if "@" in line or "vs" in line:
            parts = TEAM_TITLE_SPLIT_RE.split(line)
            if len(parts) == 2:
                away, home = (p.strip() for p in parts)
                if away and home:
                    return away, home

    raise ValueError("Could not extract team names from ESPN box score HTML.")


def _extract_game_date_iso(text: str) -> str:
    """
    Extract game date from page text and return it as an ISO date string.

    Assumptions about ESPN structure
    --------------------------------
    - Somewhere in the text (typically under 'Game Information') there is
      a date fragment like 'June 17, 2024'.
    """
    match = DATE_RE.search(text)
    if not match:
        raise ValueError("Could not locate game date in ESPN box score HTML.")

    date_str = match.group(0)
    # Example format: "June 17, 2024"
    dt = datetime.strptime(date_str, "%B %d, %Y")
    return dt.date().isoformat()


def _totals_match_to_dict(match: re.Match[str]) -> Dict[str, Any]:
    """
    Convert a regex match for a team totals line into a stats dict.

    Percentages are stored as floats in [0, 1], not 0–100.
    """
    groups = match.groups()

    pts = int(groups[0])
    fgm, fga = int(groups[1]), int(groups[2])
    tpm, tpa = int(groups[3]), int(groups[4])
    ftm, fta = int(groups[5]), int(groups[6])
    reb = int(groups[7])
    ast = int(groups[8])
    tov = int(groups[9])
    stl = int(groups[10])
    blk = int(groups[11])
    oreb = int(groups[12])
    dreb = int(groups[13])
    pf = int(groups[14])
    fg_pct = float(groups[15]) / 100.0
    tp_pct = float(groups[16]) / 100.0
    ft_pct = float(groups[17]) / 100.0

    return {
        "pts": pts,
        "fgm": fgm,
        "fga": fga,
        "fg_pct": fg_pct,
        "3pm": tpm,
        "3pa": tpa,
        "3p_pct": tp_pct,
        "ftm": ftm,
        "fta": fta,
        "ft_pct": ft_pct,
        "reb": reb,
        "ast": ast,
        "tov": tov,
        "stl": stl,
        "blk": blk,
        "oreb": oreb,
        "dreb": dreb,
        "pf": pf,
    }


def _extract_team_totals(text: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Find and parse the team-total lines for away and home teams.

    Assumptions about ESPN structure
    --------------------------------
    - For each team box score there is a "team totals" line that looks like:
        "<PTS> <FGM>-<FGA> <3PM>-<3PA> <FTM>-<FTA> "
        "<REB> <AST> <TO> <STL> <BLK> <OREB> <DREB> <PF> "
        "<FG%> <3P%> <FT%>"
      e.g.
        "88 35-78 11-37 7-13 35 18 13 4 4 7 28 20 45% 30% 54%"
    - In the page text, this pattern appears exactly twice: once for the
      away team, then for the home team.
    """
    matches = list(TOTALS_RE.finditer(text))
    if len(matches) < 2:
        raise ValueError(
            f"Expected at least two team totals rows in box score text, "
            f"found {len(matches)}."
        )

    # We treat the first match as the away team and the second as the home team.
    away_totals = _totals_match_to_dict(matches[0])
    home_totals = _totals_match_to_dict(matches[1])
    return away_totals, home_totals


def parse_boxscore(html: str, game_id: str, season: int) -> Dict[str, Any]:
    """
    Parse ESPN box score HTML and return a dict matching a wide raw-games schema.

    The returned dict includes:
    - game_id, season, date (ISO string "YYYY-MM-DD")
    - home_team_name, away_team_name
    - home_score, away_score
    - home_win (1 if home_score > away_score else 0)

    For each side (home/away), we include team totals:
    - fgm, fga, fg_pct
    - 3pm, 3pa, 3p_pct
    - ftm, fta, ft_pct
    - oreb, dreb, reb
    - ast, stl, blk, tov, pf

    Notes
    -----
    - Percentages (*_pct fields) are stored as floats in [0, 1].
    - This parser relies on ESPN's current HTML/text layout (as of 2024–25),
      particularly:
        * An <h1> header "Away Team @ Home Team" or "... vs ...".
        * A "Game Information" section containing a date like "June 17, 2024".
        * Two team-total lines per game with the numeric pattern captured by
          TOTALS_RE (away first, then home).
    """
    soup = BeautifulSoup(html, "lxml")

    # Use full text for regex-based extraction of date and team totals.
    full_text = " ".join(soup.stripped_strings)

    away_team_name, home_team_name = _extract_team_names(soup)
    game_date_iso = _extract_game_date_iso(full_text)
    away_totals, home_totals = _extract_team_totals(full_text)

    away_score = away_totals["pts"]
    home_score = home_totals["pts"]
    home_win = 1 if home_score > away_score else 0

    result: Dict[str, Any] = {
        "game_id": game_id,
        "season": season,
        "date": game_date_iso,
        "home_team_name": home_team_name,
        "away_team_name": away_team_name,
        "home_score": home_score,
        "away_score": away_score,
        "home_win": home_win,
    }

    # Helper to attach team-specific stats with "home_" / "away_" prefixes.
    def add_side(prefix: str, totals: Dict[str, Any]) -> None:
        result[f"{prefix}_fgm"] = totals["fgm"]
        result[f"{prefix}_fga"] = totals["fga"]
        result[f"{prefix}_fg_pct"] = totals["fg_pct"]
        result[f"{prefix}_3pm"] = totals["3pm"]
        result[f"{prefix}_3pa"] = totals["3pa"]
        result[f"{prefix}_3p_pct"] = totals["3p_pct"]
        result[f"{prefix}_ftm"] = totals["ftm"]
        result[f"{prefix}_fta"] = totals["fta"]
        result[f"{prefix}_ft_pct"] = totals["ft_pct"]
        result[f"{prefix}_oreb"] = totals["oreb"]
        result[f"{prefix}_dreb"] = totals["dreb"]
        result[f"{prefix}_reb"] = totals["reb"]
        result[f"{prefix}_ast"] = totals["ast"]
        result[f"{prefix}_stl"] = totals["stl"]
        result[f"{prefix}_blk"] = totals["blk"]
        result[f"{prefix}_tov"] = totals["tov"]
        result[f"{prefix}_pf"] = totals["pf"]

    add_side("home", home_totals)
    add_side("away", away_totals)

    return result
