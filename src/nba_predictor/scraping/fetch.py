from __future__ import annotations

import logging
import random
import time
from typing import Final

import requests
from requests import Response
from requests.exceptions import RequestException

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

DEFAULT_TIMEOUT: Final[float] = 10.0
DEFAULT_MAX_RETRIES: Final[int] = 3
BASE_BACKOFF_SECONDS: Final[float] = 1.0

# A simple User-Agent to avoid looking like a default script/bot.
DEFAULT_HEADERS: Final[dict[str, str]] = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36 nba-predictor/0.0.1"
    )
}


def respectful_sleep(min_seconds: float = 1.0, max_seconds: float = 2.0) -> None:
    """
    Sleep for a random duration between min_seconds and max_seconds.

    This is useful for spacing out requests to avoid hammering the remote
    server during scraping.

    Parameters
    ----------
    min_seconds : float, default 1.0
        Minimum number of seconds to sleep (inclusive).
    max_seconds : float, default 2.0
        Maximum number of seconds to sleep (inclusive).

    Raises
    ------
    ValueError
        If min_seconds is negative or max_seconds is less than min_seconds.
    """
    if min_seconds < 0:
        raise ValueError("min_seconds must be non-negative")
    if max_seconds < min_seconds:
        raise ValueError("max_seconds must be greater than or equal to min_seconds")

    delay: float = random.uniform(min_seconds, max_seconds)
    logger.debug("Sleeping for %.2f seconds between requests.", delay)
    time.sleep(delay)


def fetch_html(
    url: str,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> str:
    """
    Fetch the HTML content for the given URL with retries and exponential backoff.

    Parameters
    ----------
    url : str
        The URL to fetch.
    timeout : float, default 10.0
        Timeout (in seconds) for the HTTP request.
    max_retries : int, default 3
        Maximum number of attempts before giving up. Must be >= 1.

    Returns
    -------
    str
        The response body as text (HTML).

    Raises
    ------
    ValueError
        If max_retries is less than 1 or timeout is not positive.
    RuntimeError
        If all retries fail, wrapping the last RequestException.
    """
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    last_exception: RequestException | None = None

    for attempt in range(1, max_retries + 1):
        # Be polite for each attempt (including the first).
        respectful_sleep()

        # Apply exponential backoff before retries (not before the first attempt).
        if attempt > 1:
            backoff_seconds: float = BASE_BACKOFF_SECONDS * (2 ** (attempt - 2))
            jitter: float = random.uniform(0.0, BASE_BACKOFF_SECONDS)
            sleep_for: float = backoff_seconds + jitter
            logger.info(
                "Retrying %s in %.2f seconds (attempt %d/%d).",
                url,
                sleep_for,
                attempt,
                max_retries,
            )
            time.sleep(sleep_for)

        try:
            logger.debug(
                "Fetching URL: %s (attempt %d/%d, timeout=%.1fs)",
                url,
                attempt,
                max_retries,
                timeout,
            )
            response: Response = requests.get(url, timeout=timeout, headers=DEFAULT_HEADERS)
            response.raise_for_status()
            logger.info(
                "Successfully fetched %s (status %d) on attempt %d/%d.",
                url,
                response.status_code,
                attempt,
                max_retries,
            )
            return response.text

        except RequestException as exc:
            last_exception = exc
            logger.warning(
                "Error fetching %s on attempt %d/%d: %s",
                url,
                attempt,
                max_retries,
                exc,
                exc_info=True,
            )

    # If we reach here, all attempts have failed.
    msg = f"Failed to fetch {url!r} after {max_retries} attempts."
    logger.error(msg)
    raise RuntimeError(msg) from last_exception
