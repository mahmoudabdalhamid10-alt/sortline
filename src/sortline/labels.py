"""RealWaste material classes and the bin profiles that accept them."""

MATERIALS = [
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
]

# What each receiving stream is allowed to take. A material outside the
# accept set is contamination for that stream.
BIN_PROFILES = {
    "recycling_mixed": {
        "label": "Mixed recycling",
        "accept": {"Cardboard", "Paper", "Plastic", "Metal", "Glass"},
    },
    "organics": {
        "label": "Organics / food waste",
        "accept": {"Food Organics", "Vegetation", "Paper"},
    },
    "landfill": {
        "label": "Residual / landfill",
        "accept": set(MATERIALS),
    },
}
