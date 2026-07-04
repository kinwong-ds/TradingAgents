"""
ta_analyzer.py
==============
A thin Python wrapper around TradingAgentsGraph so you can kick off an
analysis from a script/notebook instead of the interactive `cli/main.py`
questionnaire.

Everything EXCEPT the ticker (analyst selection, research depth, LLM
company, quick-thinking engine, deep-thinking engine, etc.) is loaded
from a YAML file (default: ./TA_config.yaml, created automatically with
sane defaults the first time it's missing).

INSTALLATION
------------
Drop this file in the root of the TradingAgents repo (same level as
`cli/` and `tradingagents/`), so its imports resolve:

    TradingAgents/
    ├── cli/
    ├── tradingagents/
    ├── ta_analyzer.py   <- this file
    └── TA_config.yaml   <- generated on first run if not present

USAGE
-----
    from ta_analyzer import TradingAgentsAnalyzer

    analyzer = TradingAgentsAnalyzer()                  # loads TA_config.yaml
    result = analyzer.analyze("AAPL")                   # uses today's date
    print(result["decision"])

    # One-off override without touching the YAML file:
    result = analyzer.analyze(
        "TSLA",
        analysis_date="2026-06-15",
        overrides={"research_depth": "Deep"},
    )

    # Save markdown reports to disk (same layout the CLI produces):
    result = analyzer.analyze("SPY", save_report=True)
    print(result["report_path"])

NOTES
-----
- API keys are still read from environment variables / a `.env` file in
  the repo root (python-dotenv is loaded automatically), exactly like the
  CLI. This wrapper does not prompt for missing keys interactively — it
  raises a clear error instead, since it's meant for non-interactive use.
- Analysts are executed via `TradingAgentsGraph.propagate()`, the same
  programmatic entry point `propagate.py`/tests use, so behavior matches
  the CLI's analysis pipeline exactly (memory log, instrument-identity
  resolution, checkpointing, etc.).
"""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler

from cli.models import AnalystType, AssetType
from cli.utils import (
    detect_asset_type,
    filter_analysts_for_asset_type,
    normalize_ticker_symbol,
    provider_default_url,
)
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.llm_clients.api_key_env import get_api_key_env

# --------------------------------------------------------------------------
# Option maps — mirror cli/utils.py and cli/models.py so the YAML can use
# the same human-friendly labels the interactive CLI shows.
# --------------------------------------------------------------------------

ANALYST_NAME_TO_KEY: dict[str, str] = {
    "Market Analyst": AnalystType.MARKET.value,
    "Sentiment Analyst": AnalystType.SOCIAL.value,
    "News Analyst": AnalystType.NEWS.value,
    "Fundamentals Analyst": AnalystType.FUNDAMENTALS.value,
}
ANALYST_ORDER = ["market", "social", "news", "fundamentals"]

RESEARCH_DEPTH_TO_ROUNDS: dict[str, int] = {
    "Shallow": 1,
    "Medium": 3,
    "Deep": 5,
}

DEFAULT_CONFIG_FILENAME = "TA_config.yaml"

# Written to disk the first time TA_config.yaml is missing.
_DEFAULT_YAML_TEMPLATE: dict[str, Any] = {
    "analysts": [
        "Market Analyst",
        "Sentiment Analyst",
        "News Analyst",
        "Fundamentals Analyst",
    ],
    "research_depth": "Medium",
    "llm_provider": "openai",
    "quick_think_llm": "gpt-5.4-mini",
    "deep_think_llm": "gpt-5.5",
    "backend_url": None,
    "output_language": "English",
    "checkpoint_enabled": False,
    "google_thinking_level": None,
    "openai_reasoning_effort": None,
    "anthropic_effort": None,
    "temperature": None,
}


class _ProgressPrinter(BaseCallbackHandler):
    """LangChain callback handler that prints one-line progress updates.

    Bound once per compiled graph (so it survives across cached `.analyze()`
    calls) and toggled on/off per call via `configure()`. When enabled, it
    prints a line every time an LLM call starts and finishes — the closest
    cell-output equivalent to the CLI's live agent-status panel, since this
    hooks the same callback mechanism `cli/stats_handler.py` uses. If
    LangGraph exposes which node triggered the call (via callback metadata)
    the agent name is shown; otherwise calls are just numbered.

    This only reports LLM calls, not individual tool calls (e.g. the
    per-source news/market data fetches) — those still surface as whatever
    `logging`/`print` output the data-vendor code itself produces (like the
    Reddit-429 backoff messages), which this handler does not suppress.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.enabled = False
        self._ticker = ""
        self._start_time = 0.0
        self._call_count = 0
        self._call_started_at: dict[Any, float] = {}

    def configure(self, ticker: str, enabled: bool) -> None:
        with self._lock:
            self.enabled = enabled
            self._ticker = ticker
            self._start_time = time.time()
            self._call_count = 0
            self._call_started_at = {}

    def _elapsed(self) -> str:
        secs = int(time.time() - self._start_time)
        return f"{secs // 60:02d}:{secs % 60:02d}"

    @staticmethod
    def _agent_label(kwargs: dict) -> str:
        metadata = kwargs.get("metadata") or {}
        node = metadata.get("langgraph_node")
        return node.replace("_", " ").title() if node else "LLM call"

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._call_count += 1
            self._call_started_at[run_id] = time.time()
            count = self._call_count
        print(
            f"[{self._elapsed()}] {self._ticker}: {self._agent_label(kwargs)} "
            f"thinking... (call #{count})",
            flush=True,
        )

    def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        if not self.enabled:
            return
        with self._lock:
            started = self._call_started_at.pop(run_id, None)
        duration = f"{time.time() - started:.1f}s" if started else "?"
        tokens = ""
        try:
            usage = response.generations[0][0].message.usage_metadata
            if usage:
                tokens = f", {usage.get('input_tokens', 0)} in / {usage.get('output_tokens', 0)} out tok"
        except Exception:
            pass
        print(f"[{self._elapsed()}] {self._ticker}: ...done ({duration}{tokens})", flush=True)

    def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        if not self.enabled:
            return
        print(f"[{self._elapsed()}] {self._ticker}: LLM call failed: {error}", flush=True)


class TradingAgentsAnalyzer:
    """Programmatic entry point for running TradingAgents analyses.

    Loads default run parameters from a YAML file so callers only need to
    supply a ticker (and optionally a date) per analysis.
    """

    def __init__(
        self,
        config_path: str | os.PathLike = DEFAULT_CONFIG_FILENAME,
        **overrides: Any,
    ):
        """
        Args:
            config_path: Path to the YAML config file. Created with defaults
                if it doesn't exist yet.
            **overrides: Optional keyword overrides applied on top of the
                YAML file for the lifetime of this analyzer instance
                (e.g. TradingAgentsAnalyzer(research_depth="Deep")).
        """
        load_dotenv()  # pick up a .env file in the repo root, like the CLI does

        self.config_path = Path(config_path)
        self.settings: dict[str, Any] = self._load_settings(self.config_path)
        if overrides:
            self.settings.update(overrides)

        self._validate_settings(self.settings)

        # Cache compiled graphs (+ their attached progress printer) by config
        # fingerprint so repeated `.analyze()` calls with the same settings
        # don't rebuild the LLM clients / graph every time.
        self._graph_cache: dict[tuple, tuple[TradingAgentsGraph, _ProgressPrinter]] = {}

    # ------------------------------------------------------------------
    # Config loading / validation
    # ------------------------------------------------------------------

    @staticmethod
    def write_default_config(path: str | os.PathLike = DEFAULT_CONFIG_FILENAME) -> Path:
        """Write the built-in default settings to `path` as YAML."""
        path = Path(path)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(_DEFAULT_YAML_TEMPLATE, f, sort_keys=False)
        return path

    @classmethod
    def _load_settings(cls, path: Path) -> dict[str, Any]:
        if not path.exists():
            cls.write_default_config(path)
            print(f"[TradingAgentsAnalyzer] No config found at {path} — wrote defaults.")

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        merged = dict(_DEFAULT_YAML_TEMPLATE)
        merged.update(data)
        return merged

    @staticmethod
    def _validate_settings(settings: dict[str, Any]) -> None:
        analysts = settings.get("analysts") or []
        unknown = [a for a in analysts if a not in ANALYST_NAME_TO_KEY]
        if unknown:
            raise ValueError(
                f"Unknown analyst(s) {unknown} in config. "
                f"Valid options: {list(ANALYST_NAME_TO_KEY)}"
            )
        if not analysts:
            raise ValueError("At least one analyst must be selected in the config.")

        depth = settings.get("research_depth")
        if isinstance(depth, str):
            if depth not in RESEARCH_DEPTH_TO_ROUNDS:
                raise ValueError(
                    f"Unknown research_depth '{depth}'. "
                    f"Valid options: {list(RESEARCH_DEPTH_TO_ROUNDS)}"
                )
        elif depth not in (1, 3, 5):
            raise ValueError(
                "research_depth must be 'Shallow', 'Medium', 'Deep', or an "
                "explicit round count of 1, 3, or 5."
            )

        if not settings.get("llm_provider"):
            raise ValueError("llm_provider must be set in the config.")
        if not settings.get("quick_think_llm"):
            raise ValueError("quick_think_llm must be set in the config.")
        if not settings.get("deep_think_llm"):
            raise ValueError("deep_think_llm must be set in the config.")

    def _check_api_key(self, provider: str) -> None:
        """Fail fast with a clear message if the provider's API key is missing."""
        env_var = get_api_key_env(provider)
        if env_var and not os.environ.get(env_var):
            raise RuntimeError(
                f"Missing API key for provider '{provider}': set the "
                f"{env_var} environment variable (or add it to a .env file "
                "in the repo root) before calling analyze()."
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolved_research_depth(self, settings: dict[str, Any]) -> int:
        depth = settings["research_depth"]
        return RESEARCH_DEPTH_TO_ROUNDS[depth] if isinstance(depth, str) else depth

    def _resolved_analyst_keys(
        self, settings: dict[str, Any], asset_type: AssetType
    ) -> list[str]:
        keys = {ANALYST_NAME_TO_KEY[a] for a in settings["analysts"]}
        ordered = [k for k in ANALYST_ORDER if k in keys]
        return filter_analysts_for_asset_type(ordered, asset_type)

    def _build_run_config(self, settings: dict[str, Any]) -> dict[str, Any]:
        config = DEFAULT_CONFIG.copy()
        depth = self._resolved_research_depth(settings)
        config["max_debate_rounds"] = depth
        config["max_risk_discuss_rounds"] = depth

        provider = settings["llm_provider"].lower()
        config["llm_provider"] = provider
        config["quick_think_llm"] = settings["quick_think_llm"]
        config["deep_think_llm"] = settings["deep_think_llm"]
        config["backend_url"] = settings.get("backend_url") or provider_default_url(provider)
        config["output_language"] = settings.get("output_language") or "English"

        if settings.get("checkpoint_enabled") is not None:
            config["checkpoint_enabled"] = bool(settings["checkpoint_enabled"])

        for key in (
            "google_thinking_level",
            "openai_reasoning_effort",
            "anthropic_effort",
            "temperature",
        ):
            if settings.get(key) is not None:
                config[key] = settings[key]

        return config

    def _get_graph(
        self, analyst_keys: list[str], config: dict[str, Any]
    ) -> tuple[TradingAgentsGraph, _ProgressPrinter]:
        cache_key = (
            tuple(analyst_keys),
            config["llm_provider"],
            config["quick_think_llm"],
            config["deep_think_llm"],
            config["backend_url"],
            config["max_debate_rounds"],
            config["max_risk_discuss_rounds"],
        )
        entry = self._graph_cache.get(cache_key)
        if entry is None:
            printer = _ProgressPrinter()
            # `callbacks` is bound directly on each LLM client at construction
            # time, so it fires on every LLM call regardless of which method
            # (propagate/analyze) triggers it — no changes to the graph's
            # internal run logic needed for progress output to work.
            graph = TradingAgentsGraph(analyst_keys, config=config, debug=False, callbacks=[printer])
            entry = (graph, printer)
            self._graph_cache[cache_key] = entry
        return entry

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        ticker: str,
        analysis_date: str | None = None,
        overrides: dict[str, Any] | None = None,
        save_report: bool = False,
        save_path: str | os.PathLike | None = None,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """Run a full TradingAgents analysis for `ticker`.

        Args:
            ticker: Ticker symbol, e.g. "AAPL", "0700.HK", "BTC-USD".
            analysis_date: "YYYY-MM-DD"; defaults to today.
            overrides: One-off overrides merged on top of the loaded config
                for this call only (e.g. {"research_depth": "Deep"}).
            save_report: If True, writes the markdown report tree to disk
                (same layout the CLI produces under results_dir/reports).
            save_path: Optional explicit directory for the saved report.
            verbose: If True, prints a running line to the cell/console each
                time an agent starts and finishes an LLM call (with elapsed
                time and token counts), instead of staying silent until the
                whole run completes. This is not the CLI's live dashboard,
                but it gives a sense of progress during a long run. Any
                logging the data-vendor code itself emits (e.g. rate-limit
                backoff messages) still appears independently of this flag.

        Returns:
            dict with keys: ticker, asset_type, analysis_date, decision,
            final_state, report_path (None unless save_report=True).
        """
        settings = dict(self.settings)
        if overrides:
            settings.update(overrides)
            self._validate_settings(settings)

        normalized_ticker = normalize_ticker_symbol(ticker)
        asset_type = detect_asset_type(normalized_ticker)
        resolved_date = analysis_date or datetime.now().strftime("%Y-%m-%d")

        config = self._build_run_config(settings)
        self._check_api_key(config["llm_provider"])

        analyst_keys = self._resolved_analyst_keys(settings, asset_type)
        if not analyst_keys:
            raise ValueError(
                "No analysts remain after filtering for asset type "
                f"'{asset_type.value}'. Check the 'analysts' list in your config."
            )

        graph, printer = self._get_graph(analyst_keys, config)
        printer.configure(ticker=normalized_ticker, enabled=verbose)

        if verbose:
            print(
                f"[00:00] {normalized_ticker}: starting analysis for {resolved_date} "
                f"with analysts {analyst_keys} (research depth: "
                f"{config['max_debate_rounds']} round(s))...",
                flush=True,
            )

        try:
            final_state, decision = graph.propagate(
                normalized_ticker, resolved_date, asset_type=asset_type.value
            )
        finally:
            printer.enabled = False

        if verbose:
            print(f"[{printer._elapsed()}] {normalized_ticker}: analysis complete.", flush=True)

        report_path = None
        if save_report:
            report_path = graph.save_reports(final_state, normalized_ticker, save_path=save_path)

        return {
            "ticker": normalized_ticker,
            "asset_type": asset_type.value,
            "analysis_date": resolved_date,
            "decision": decision,
            "final_state": final_state,
            "report_path": report_path,
        }


if __name__ == "__main__":
    # Minimal smoke-test / usage example.
    analyzer = TradingAgentsAnalyzer()
    result = analyzer.analyze("SPY")
    print("Decision:", result["decision"])
