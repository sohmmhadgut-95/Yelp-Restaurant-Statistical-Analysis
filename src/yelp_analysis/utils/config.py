"""Central configuration and constants for the Yelp restaurant analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {"business_id", "stars", "review_count", "categories", "city", "is_open"}
)

OPTIONAL_BUSINESS_COLUMNS: tuple[str, ...] = (
    "name",
    "address",
    "state",
    "postal_code",
    "latitude",
    "longitude",
    "attributes",
    "hours",
)

DEFAULT_INPUT = Path("data/raw/restaurants.csv")
LEGACY_DEFAULT_INPUT = Path("restaurants.csv")
DEFAULT_OUTPUT_DIR = Path("outputs")
DEFAULT_MIN_GROUP_SIZE = 30
DEFAULT_BINOM_N = 10
DEFAULT_BINOM_K = 7
DEFAULT_ALPHA = 0.05
DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_RANDOM_SEED = 42
DEFAULT_TOP_CATEGORIES = 15
DEFAULT_CHUNK_SIZE = 50_000

# Colorblind-safe Okabe-Ito-inspired palette tuned for clean white backgrounds.
PALETTE: dict[str, str] = {
    "primary": "#1D4ED8",      # Deep blue
    "secondary": "#0F766E",    # Teal
    "accent": "#D97706",       # Amber
    "danger": "#B91C1C",       # Crimson
    "purple": "#6D28D9",       # Violet
    "muted": "#64748B",        # Slate gray
    "light_bg": "#F8FAFC",     # Subtle panel background
    "grid": "#E2E8F0",         # Soft gridline
}

# Generic Yelp labels excluded when ranking specific cuisines / subcategories.
GENERIC_CATEGORY_TOKENS: frozenset[str] = frozenset(
    {
        "restaurants",
        "food",
        "event planning & services",
        "nightlife",
        "bars",
    }
)


@dataclass(frozen=True)
class AnalysisConfig:
    """Validated configuration governing a single pipeline run."""

    input_path: Path = DEFAULT_INPUT
    output_dir: Path = DEFAULT_OUTPUT_DIR
    reviews_path: Path | None = None
    users_path: Path | None = None
    tips_path: Path | None = None
    checkins_path: Path | None = None
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE
    binom_n: int = DEFAULT_BINOM_N
    binom_k: int = DEFAULT_BINOM_K
    alpha: float = DEFAULT_ALPHA
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
    top_categories: int = DEFAULT_TOP_CATEGORIES
    random_seed: int = DEFAULT_RANDOM_SEED
    chunk_size: int | None = None
    run_regression: bool = True
    save_plots: bool = True
    save_processed_data: bool = True
    max_plot_points: int = 20_000
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.min_group_size < 1:
            raise ValueError(f"min_group_size must be >= 1, got {self.min_group_size}.")
        if self.binom_n < 1:
            raise ValueError(f"binom_n must be >= 1, got {self.binom_n}.")
        if not (0 <= self.binom_k <= self.binom_n):
            raise ValueError(
                f"binom_k must be between 0 and binom_n ({self.binom_n}), got {self.binom_k}."
            )
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must be strictly between 0 and 1, got {self.alpha}.")
        if not (0.0 < self.confidence_level < 1.0):
            raise ValueError(
                f"confidence_level must be strictly between 0 and 1, got {self.confidence_level}."
            )
        if self.top_categories < 2:
            raise ValueError(f"top_categories must be >= 2, got {self.top_categories}.")
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1 when specified, got {self.chunk_size}.")
        if self.max_plot_points < 100:
            raise ValueError(f"max_plot_points must be >= 100, got {self.max_plot_points}.")

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def reports_dir(self) -> Path:
        return self.output_dir / "reports"


def resolve_default_input_path(requested: Path | None) -> Path:
    """Resolve the input path, checking legacy root path if default is absent."""
    if requested is not None:
        return requested
    if DEFAULT_INPUT.exists():
        return DEFAULT_INPUT
    if LEGACY_DEFAULT_INPUT.exists():
        return LEGACY_DEFAULT_INPUT
    return DEFAULT_INPUT
