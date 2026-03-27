from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from ..config import RAW_DIR, PROCESSED_DIR, MODELS_DIR
from ..scraping.pipeline import scrape_season
from ..modeling.predict import predict_game


def _configure_logging(verbosity: int) -> None:
    """
    Configure basic logging to stdout.

    verbosity = 0 -> INFO
    verbosity >= 1 -> DEBUG
    """
    if logging.getLogger().handlers:
        # Avoid reconfiguring if already set up by caller.
        return

    level = logging.INFO
    if verbosity >= 1:
        level = logging.DEBUG

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


# ---------------------------------------------------------------------------
# scrape subcommand
# ---------------------------------------------------------------------------

def _add_scrape_subcommand(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """
    Register the `scrape` subcommand with the given subparsers object.
    """
    parser = subparsers.add_parser(
        "scrape",
        help="Scrape ESPN NBA games for one or more seasons.",
        description=(
            "Scrape all (completed) regular-season games from ESPN schedule/boxscore "
            "pages and write season CSV files into the raw data directory."
        ),
    )

    parser.add_argument(
        "--start-season",
        type=int,
        required=True,
        help="Starting season year (e.g., 2005 for the 2005–2006 NBA season).",
    )
    parser.add_argument(
        "--end-season",
        type=int,
        required=True,
        help="Ending season year (inclusive).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity (repeat for more detail).",
    )

    parser.set_defaults(func=_run_scrape_command)


def _run_scrape_command(args: argparse.Namespace) -> None:
    """
    Implementation for the `scrape` subcommand.
    """
    start_season: int = args.start_season
    end_season: int = args.end_season

    if end_season < start_season:
        raise SystemExit(
            f"--end-season ({end_season}) must be greater than or equal to "
            f"--start-season ({start_season})."
        )

    _configure_logging(args.verbose)

    raw_dir: Path = RAW_DIR
    print(f"[CLI] Using RAW_DIR: {raw_dir}")

    for season in range(start_season, end_season + 1):
        output_path = raw_dir / f"games_{season}.csv"
        print(f"[CLI] Scraping season {season} -> {output_path}")
        scrape_season(season, str(output_path))
        print(f"[CLI] Finished season {season}")


# ---------------------------------------------------------------------------
# predict subcommand
# ---------------------------------------------------------------------------

def _add_predict_subcommand(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """
    Register the `predict` subcommand with the given subparsers object.
    """
    parser = subparsers.add_parser(
        "predict",
        help="Predict the outcome of a single NBA game.",
        description=(
            "Predict the probability that the home team wins a given matchup, "
            "using historical team_games_with_features data and a trained model."
        ),
    )

    parser.add_argument(
        "--home-team",
        required=True,
        help='Home team name (must match team_name in the data, e.g. "Denver Nuggets").',
    )
    parser.add_argument(
        "--away-team",
        required=True,
        help='Away team name (must match team_name in the data, e.g. "Los Angeles Lakers").',
    )
    parser.add_argument(
        "--date",
        required=True,
        help='Game date in ISO format "YYYY-MM-DD". Only games before this date are used as history.',
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity (repeat for more detail).",
    )

    parser.set_defaults(func=_run_predict_command)


def _run_predict_command(args: argparse.Namespace) -> None:
    """
    Implementation for the `predict` subcommand.
    """
    _configure_logging(args.verbose)

    home_team: str = args.home_team
    away_team: str = args.away_team
    date: str = args.date

    # By convention, store the long team-games-with-features dataset in PROCESSED_DIR,
    # and the best model in MODELS_DIR.
    team_games_path: Path = PROCESSED_DIR / "team_games_with_features.parquet"
    model_path: Path = MODELS_DIR / "best_model.joblib"

    print(f"[CLI] Using team_games_with_features: {team_games_path}")
    print(f"[CLI] Using model: {model_path}")
    print(f"[CLI] Predicting {home_team} vs {away_team} on {date}")

    try:
        result = predict_game(
            home_team=home_team,
            away_team=away_team,
            date=date,
            team_games_path=str(team_games_path),
            model_path=str(model_path),
        )
    except Exception as exc:
        print(f"[CLI] Prediction failed: {exc}")
        raise SystemExit(1) from exc

    proba = float(result["home_win_proba"])
    pct = proba * 100.0

    print(
        f"[CLI] Predicted probability that {home_team} beats {away_team} "
        f"on {date}: {proba:.3f} ({pct:.1f}%)"
    )


# ---------------------------------------------------------------------------
# Top-level parser and entry point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """
    Build the top-level argument parser for the nba_predictor CLI.
    """
    parser = argparse.ArgumentParser(
        prog="nba_predictor.cli",
        description="Command-line interface for the nba-predictor project.",
    )

    subparsers = parser.add_subparsers(
        title="subcommands",
        dest="command",
        required=True,
    )

    _add_scrape_subcommand(subparsers)
    _add_predict_subcommand(subparsers)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """
    Entry point for the nba_predictor CLI.

    Examples
    --------
    Scrape seasons 2005 through 2024 (inclusive):

        python -m nba_predictor.cli scrape --start-season 2005 --end-season 2024

    Predict a single game:

        python -m nba_predictor.cli predict \\
          --home-team "Denver Nuggets" \\
          --away-team "Los Angeles Lakers" \\
          --date "2024-12-01"
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # Dispatch to the subcommand implementation.
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
