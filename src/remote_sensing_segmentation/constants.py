CLASS_NAMES = [
    "unknown",
    "bareland",
    "rangeland",
    "developed_space",
    "road",
    "tree",
    "water",
    "agriculture_land",
    "building",
]

CLASS_RGB = {
    "unknown": [0, 0, 0],
    "bareland": [128, 0, 0],
    "rangeland": [0, 255, 36],
    "developed_space": [148, 148, 148],
    "road": [255, 255, 255],
    "tree": [34, 97, 38],
    "water": [0, 69, 255],
    "agriculture_land": [75, 181, 73],
    "building": [222, 31, 7],
}

CLASS_GREY = {name: idx for idx, name in enumerate(CLASS_NAMES)}

