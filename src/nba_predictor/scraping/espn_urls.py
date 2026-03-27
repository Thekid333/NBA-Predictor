from __future__ import annotations

from datetime import date, timedelta
from typing import List

# ---------------------------------------------------------------------------
# ESPN schedule URL generation
# ---------------------------------------------------------------------------

def season_schedule_urls(season: int) -> List[str]:
    """
    Return a list of ESPN schedule URLs that together cover all regular-season games
    for this season.

    Assumptions about ESPN URL patterns
    -----------------------------------
    - League-wide daily schedule pages live at URLs of the form:

        https://www.espn.com/nba/schedule/_/date/YYYYMMDD

      For example:
        https://www.espn.com/nba/schedule/_/date/20231025

    - `season` is the starting year of the NBA season. For example:
        - 2023 -> 2023–2024 NBA season
        - 2024 -> 2024–2025 NBA season

    - The regular season runs (approximately) from:
        October 1 of `season` through April 30 of `season + 1`.

      This date range may include some days with no games (harmless) and may
      slightly overshoot/undershoot the actual schedule. If you need more
      precise coverage, adjust `start_date` / `end_date` accordingly.

    Notes
    -----
    - This function simply generates one URL per calendar day in the chosen
      window. It does *not* itself filter by regular-season (`seasontype=2`);
      we rely on downstream logic and/or data cleaning for that if needed.
    """
    # Approximate regular-season window.
    start_date = date(season, 10, 1)
    end_date = date(season + 1, 4, 30)

    urls: List[str] = []
    current = start_date
    while current <= end_date:
        ymd = current.strftime("%Y%m%d")
        # If ESPN changes this pattern, update the base here.
        url = f"https://www.espn.com/nba/schedule/_/date/{ymd}"
        urls.append(url)
        current += timedelta(days=1)

    return urls
