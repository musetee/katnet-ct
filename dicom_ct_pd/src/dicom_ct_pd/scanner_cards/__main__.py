"""List the registered scanner cards, including plugins, and their calibration offsets.

    python -m dicom_ct_pd.scanner_cards

Plugin modules named in ``DICOM_CT_PD_SCANNER_CARD_PLUGINS`` (or legacy
``KATNET_SCANNER_CARD_PLUGINS``) are imported first.
"""

import os

from . import registry


def main() -> None:
    registry.load_scanner_card_plugins()
    for env_var in registry.PLUGIN_ENV_VARS:
        plugins = os.environ.get(env_var, "").strip()
        if env_var == registry.PLUGIN_ENV_VAR or plugins:
            print(f"{env_var}={plugins or '(not set)'}")
    print(f"{'card_id':32} {'scanner':34} manufacturers")
    for card in registry.SCANNER_CARDS:
        print(f"{card.card_id:32} {card.scanner_name:34} {', '.join(card.manufacturers)}")
    default = registry.DEFAULT_CARD
    print(f"{default.card_id:32} {default.scanner_name:34} (any other manufacturer)")
    print()
    print(f"{'card_id':32} {'col':>6} {'row':>6} {'x':>4} {'y':>4} {'z':>4}  calibration file")
    for card in [*registry.SCANNER_CARDS, default]:
        try:
            c = card.load_calibration()
        except (OSError, ValueError) as error:
            print(f"{card.card_id:32} {error}")
            continue
        print(f"{card.card_id:32} {c.detector_col_offset:6g} {c.detector_row_offset:6g} {c.x_index_offset:4g} "
              f"{c.y_index_offset:4g} {c.z_index_offset:4g}  {c.source}")


if __name__ == "__main__":
    main()
