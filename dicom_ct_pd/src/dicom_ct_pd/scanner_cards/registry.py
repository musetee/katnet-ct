"""Resolve scanner metadata without changing the established vendor mappings."""

import importlib
import importlib.util
import logging
import os
from pathlib import Path
import sys

from .base import ScannerCard
from .default import DefaultDicomCtPdCard
from .ge_discovery_ct750 import GEDiscoveryCT750Card
from .siemens_definition_flash import SiemensDefinitionFlashCard


logger = logging.getLogger(__name__)
SCANNER_CARDS: list[ScannerCard] = [
    GEDiscoveryCT750Card(), SiemensDefinitionFlashCard(),
]
# Comma-separated module names or .py file paths that call
# register_scanner_card() when imported. Both the standalone variable and the
# legacy KatNet variable are honored.
PLUGIN_ENV_VAR = "DICOM_CT_PD_SCANNER_CARD_PLUGINS"
LEGACY_PLUGIN_ENV_VAR = "KATNET_SCANNER_CARD_PLUGINS"
PLUGIN_ENV_VARS = (PLUGIN_ENV_VAR, LEGACY_PLUGIN_ENV_VAR)
_plugins_loaded = False
DEFAULT_CARD = DefaultDicomCtPdCard()


def register_scanner_card(card: ScannerCard, *, replace: bool = False) -> ScannerCard:
    """Add a card from outside this package, e.g. a private scanner profile."""
    if not isinstance(card, ScannerCard):
        raise TypeError(f"Expected a ScannerCard instance, got {type(card).__name__}")
    existing = [index for index, registered in enumerate(SCANNER_CARDS)
                if registered.card_id == card.card_id]
    if existing and not replace:
        raise ValueError(f"Scanner card {card.card_id!r} is already registered")
    for index in reversed(existing):
        del SCANNER_CARDS[index]
    SCANNER_CARDS.append(card)
    logger.debug("Registered scanner card %s", card.card_id)
    return card


def _import_plugin_file(path: Path, index: int, *, env_var: str = PLUGIN_ENV_VAR) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{env_var}: plugin file does not exist: {path}")
    module_name = f"dicom_ct_pd_scanner_card_plugin_{index}_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[module_name]
        raise


def load_scanner_card_plugins() -> None:
    """Import plugins named in ``DICOM_CT_PD_SCANNER_CARD_PLUGINS`` or ``KATNET_SCANNER_CARD_PLUGINS`` once.

    Each entry is a module name on ``sys.path`` or a path to a ``.py`` file.
    A file is loaded on its own, so it must use absolute imports.
    """
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True
    seen: set[str] = set()
    entries: list[tuple[str, str]] = []
    for env_var in PLUGIN_ENV_VARS:
        for raw in os.environ.get(env_var, "").split(","):
            entry = raw.strip()
            if entry and entry not in seen:
                seen.add(entry)
                entries.append((env_var, entry))
    for index, (env_var, entry) in enumerate(entries):
        if entry.lower().endswith(".py"):
            _import_plugin_file(
                Path(os.path.expandvars(entry)).expanduser().resolve(),
                index,
                env_var=env_var,
            )
        else:
            importlib.import_module(entry)
        logger.debug("Loaded scanner card plugin %s (from %s)", entry, env_var)


def _normalize(value: str) -> str:
    return " ".join(str(value).casefold().split())


def select_scanner_card(manufacturer: str, model_name: str = "Unknown") -> ScannerCard:
    """Use the original manufacturer mapping; models disambiguate future cards.

    With one profile for a manufacturer, unrecognized model metadata retains
    the old mapping and emits a warning rather than changing the image grid.
    An unregistered manufacturer falls back to the generic default card.
    """
    load_scanner_card_plugins()
    manufacturer_key = _normalize(manufacturer)
    candidates = [card for card in SCANNER_CARDS
                  if manufacturer_key in {_normalize(alias) for alias in card.manufacturers}]
    if not candidates:
        supported = ", ".join(alias for card in SCANNER_CARDS for alias in card.manufacturers)
        logger.warning("No scanner card for manufacturer=%r, model=%r; using the generic card %s. "
                       "Registered manufacturer values: %s. Register a card if this scanner "
                       "needs its own calibration.", manufacturer, model_name,
                       DEFAULT_CARD.card_id, supported)
        return DEFAULT_CARD
    model_key = _normalize(model_name)
    matched = [card for card in candidates
               if model_key in {_normalize(alias) for alias in card.model_aliases}]
    if len(matched) == 1:
        card = matched[0]
    elif len(candidates) == 1:
        card = candidates[0]
        if model_key not in {"", "unknown", "none"}:
            logger.warning("Unrecognized model %r for manufacturer %r; retaining the existing "
                           "manufacturer-based scanner card %s", model_name, manufacturer, card.card_id)
    else:
        choices = ", ".join(card.card_id for card in candidates)
        raise ValueError(f"Ambiguous scanner: manufacturer={manufacturer!r}, model={model_name!r}; "
                         f"candidate cards: {choices}")
    logger.info("Scanner card: %s (version %s), manufacturer=%r, model=%r",
                card.card_id, card.version, manufacturer, model_name)
    return card
