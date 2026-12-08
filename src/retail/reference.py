"""Reference data: UK bank holidays and keyword-based product categories.

Both are *derived* reference data and are labelled as such in the dataset card.
"""
from __future__ import annotations

import re

# England & Wales bank holidays (source: gov.uk/bank-holidays historical list),
# incl. the 2011 Royal Wedding holiday.
UK_BANK_HOLIDAYS = [
    "2009-12-25", "2009-12-28",
    "2010-01-01", "2010-04-02", "2010-04-05", "2010-05-03", "2010-05-31",
    "2010-08-30", "2010-12-27", "2010-12-28",
    "2011-01-03", "2011-04-22", "2011-04-25", "2011-04-29", "2011-05-02",
    "2011-05-30", "2011-08-29", "2011-12-26", "2011-12-27",
]

# Ordered rules: the first matching category wins. Each key is matched at the
# START of a word (regex \bKEY), so "RING" matches "RINGS" but not "STRING".
CATEGORY_RULES: list[tuple[str, list[str]]] = [
    ("Seasonal & Christmas", ["CHRISTMAS", "XMAS", "ADVENT", "SANTA", "REINDEER",
                              "SNOWFLAKE", "EASTER", "HALLOWEEN", "NATIVITY", "ANGEL",
                              "TINSEL", "BAUBLE"]),
    ("Fashion & Accessories", ["NECKLACE", "BRACELET", "EARRING", "RING", "HAIR",
                               "PURSE", "SCARF", "SLIPPER", "HAT", "GLOVE", "JEWEL",
                               "WALLET", "BROOCH", "CHARM", "HANDBAG", "SHOPPER",
                               "UMBRELLA"]),
    ("Kitchen & Dining", ["MUG", "CUP", "PLATE", "BOWL", "TEA", "CAKE", "BAKING",
                          "KITCHEN", "JAR", "NAPKIN", "LUNCH", "SPOON",
                          "CUTLERY", "TRAY", "APRON", "OVEN", "COOK", "JUG",
                          "GLASS", "COASTER", "BISCUIT", "PANTRY", "RECIPE",
                          "CHOPSTICK", "BEAKER", "EGG"]),
    ("Bags & Storage", ["BAG", "BOX", "TIN", "STORAGE", "BASKET", "HAMPER",
                        "CRATE", "DRAWER", "CASE", "TRUNK"]),
    ("Stationery & Gift Wrap", ["CARD", "WRAP", "PAPER", "NOTEBOOK", "PEN", "PENCIL",
                                "STICKER", "TAPE", "RIBBON", "GIFT", "ENVELOPE",
                                "CALENDAR", "BUNTING", "BOOK", "ERASER", "PARTY",
                                "BALLOON", "STAMP", "CRAYON"]),
    ("Home Decor & Lighting", ["CANDLE", "LIGHT", "LANTERN", "HOLDER", "FRAME",
                               "CLOCK", "MIRROR", "CUSHION", "DOORMAT", "SIGN",
                               "HEART", "WALL", "VASE", "ORNAMENT", "DECORATION",
                               "HANGING", "CHIME", "WREATH", "GARLAND", "DOORSTOP",
                               "HOOK", "BELL", "FLOWER", "QUILT", "THROW", "BOTTLE",
                               "PHOTO", "PICTURE", "PLAQUE"]),
    ("Toys & Kids", ["TOY", "GAME", "DOLL", "CHILDREN", "CHILDS", "KIDS", "PLAYHOUSE",
                     "SPACEBOY", "PUZZLE", "JIGSAW", "SKIPPING", "PAINT",
                     "BABY", "TEDDY", "SOLDIER", "MAGIC", "PLAY"]),
    ("Garden & Outdoor", ["GARDEN", "PLANT", "WATERING", "BIRD", "PARASOL",
                          "PICNIC", "HERB", "SEED"]),
]
DEFAULT_CATEGORY = "Other"


def _pattern(keys: list[str]) -> str:
    return r"\b(" + "|".join(re.escape(k) for k in keys) + ")"


_COMPILED = [(cat, re.compile(_pattern(keys), re.IGNORECASE)) for cat, keys in CATEGORY_RULES]


def categorise(description: str | None) -> str:
    if not description:
        return DEFAULT_CATEGORY
    for cat, rx in _COMPILED:
        if rx.search(description):
            return cat
    return DEFAULT_CATEGORY


def category_case_sql(col: str = "description") -> str:
    """Same rules as categorise(), as a Spark SQL CASE (runs in the JVM, no Python UDF)."""
    parts = ["CASE"]
    for cat, keys in CATEGORY_RULES:
        pat = "(?i)" + _pattern(keys).replace("\\", "\\\\")
        parts.append(f" WHEN {col} IS NOT NULL AND {col} RLIKE '{pat}' THEN '{cat}'")
    parts.append(f" ELSE '{DEFAULT_CATEGORY}' END")
    return "".join(parts)
