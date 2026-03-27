from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .espn_urls import season_schedule_urls
from .fetch import fetch_html
from .parse_boxscore import parse_boxscore
from .parse_schedule import GameLink, parse_schedule_page

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def scrape_season(season: int, output_path: str) -> None:
    """
    Use season_schedule_urls, fetch_html, parse_schedule_page, and parse_boxscore
    to scrape all (completed) regular-season games for a given season and save a
    CSV to `output_path`.

    Workflow
    --------
    1. Generate daily schedule URLs for the target season using season_schedule_urls.
    2. For each schedule URL:
       - Fetch HTML via fetch_html (which already includes respectful sleep and
         exponential backoff).
       - Parse completed games via parse_schedule_page, yielding GameLink entries.
    3. Deduplicate games by game_id (some games may appear on multiple pages).
    4. For each unique GameLink:
       - Fetch the box score HTML via fetch_html.
       - Parse a wide, game-level dict via parse_boxscore.
    5. Accumulate all successful game dicts into a pandas DataFrame and save it
       to `output_path`.
    6. Record failed box score scrapes (network or parsing errors) into a separate
       CSV file named `failed_games_<season>.csv` in the same directory as
       `output_path`.

    Rate limiting
    -------------
    - All HTTP calls use fetch_html, which:
        * Sleeps a small random amount between attempts (via respectful_sleep).
        * Uses exponential backoff for retries.
      This keeps request volume modest and spreads calls out over time.

    Parameters
    ----------
    season : int
        Starting year of the NBA season (e.g. 2023 for 2023–2024).
    output_path : str
        Filesystem path where the main scraped games CSV should be written.
    """
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Starting scrape_season for season=%d; output=%s", season, output_path_obj)

    # ----------------------------------------------------------------------
    # 1. Generate schedule URLs
    # ----------------------------------------------------------------------
    schedule_urls = season_schedule_urls(season)
    logger.info("Generated %d schedule URLs for season %d.", len(schedule_urls), season)

    # ----------------------------------------------------------------------
    # 2. Scrape schedule pages -> GameLink entries
    # ----------------------------------------------------------------------
    all_links: List[GameLink] = []
    for idx, url in enumerate(schedule_urls, start=1):
        logger.info("Fetching schedule page %d/%d: %s", idx, len(schedule_urls), url)
        try:
            html = fetch_html(url)
        except Exception as exc:
            logger.warning("Failed to fetch schedule page %s: %s", url, exc, exc_info=True)
            continue

        try:
            links = parse_schedule_page(html, season=season)
        except Exception as exc:
            logger.warning("Failed to parse schedule page %s: %s", url, exc, exc_info=True)
            continue

        if links:
            logger.info(
                "Found %d completed games on schedule page %d/%d.",
                len(links),
                idx,
                len(schedule_urls),
            )
            all_links.extend(links)

    if not all_links:
        logger.warning("No games found for season %d; nothing to write.", season)
        # Write an empty CSV with basic columns as a sanity artifact
        empty_df = pd.DataFrame()
        empty_df.to_csv(output_path_obj, index=False)
        return

    # ----------------------------------------------------------------------
    # 3. Deduplicate GameLink entries by game_id
    # ----------------------------------------------------------------------
    unique_games: Dict[str, GameLink] = {}
    for gl in all_links:
        if gl.game_id not in unique_games:
            unique_games[gl.game_id] = gl
        else:
            # If the date differs between schedule pages, log it (rare but possible).
            existing = unique_games[gl.game_id]
            if existing.date != gl.date:
                logger.debug(
                    "Game %s appears with multiple dates (%s, %s); keeping the first.",
                    gl.game_id,
                    existing.date,
                    gl.date,
                )

    unique_links: List[GameLink] = list(unique_games.values())
    logger.info(
        "After deduplication, %d unique games remain for season %d.",
        len(unique_links),
        season,
    )

    # ----------------------------------------------------------------------
    # 4. Fetch and parse box scores for each game
    # ----------------------------------------------------------------------
    rows: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []

    for idx, gl in enumerate(unique_links, start=1):
        logger.info(
            "Fetching box score %d/%d for game_id=%s (%s).",
            idx,
            len(unique_links),
            gl.game_id,
            gl.date,
        )
        try:
            box_html = fetch_html(gl.boxscore_url)
        except Exception as exc:
            logger.warning(
                "Failed to fetch box score for game_id=%s: %s",
                gl.game_id,
                exc,
                exc_info=True,
            )
            failed.append(
                {
                    "game_id": gl.game_id,
                    "date": gl.date,
                    "boxscore_url": gl.boxscore_url,
                    "error": f"fetch_error: {exc}",
                }
            )
            continue

        try:
            row = parse_boxscore(box_html, game_id=gl.game_id, season=season)

            # Optionally reconcile/override date from schedule vs boxscore.
            # We prefer the box score's own date if present; otherwise, use schedule date.
            if "date" not in row or not row["date"]:
                row["date"] = gl.date

            rows.append(row)
        except Exception as exc:
            logger.warning(
                "Failed to parse box score for game_id=%s: %s",
                gl.game_id,
                exc,
                exc_info=True,
            )
            failed.append(
                {
                    "game_id": gl.game_id,
                    "date": gl.date,
                    "boxscore_url": gl.boxscore_url,
                    "error": f"parse_error: {exc}",
                }
            )

    # ----------------------------------------------------------------------
    # 5. Save main dataset and failed-games log
    # ----------------------------------------------------------------------
    if not rows:
        logger.warning("No successfully parsed games for season %d.", season)
        games_df = pd.DataFrame()
    else:
        games_df = pd.DataFrame(rows)

    games_df.to_csv(output_path_obj, index=False)
    logger.info(
        "Wrote %d games to %s for season %d.",
        len(games_df),
        output_path_obj,
        season,
    )

    # Failed games CSV
    failed_path = output_path_obj.with_name(f"failed_games_{season}.csv")
    if failed:
        failed_df = pd.DataFrame(failed)
        failed_df.to_csv(failed_path, index=False)
        logger.info(
            "Recorded %d failed games to %s.",
            len(failed),
            failed_path,
        )
    else:
        # Write an empty file with standard columns, mainly as a trace artifact.
        failed_df = pd.DataFrame(columns=["game_id", "date", "boxscore_url", "error"])
        failed_df.to_csv(failed_path, index=False)
        logger.info("No failed games; wrote empty failed-games file to %s.", failed_path)
