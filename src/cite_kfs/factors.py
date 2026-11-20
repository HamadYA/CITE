"""English vocabularies and prompt templates from the Sa2vaNew selector."""

import re


COLOR_WORDS = {
    'black', 'white', 'red', 'green', 'blue', 'yellow', 'orange', 'brown',
    'gray', 'grey', 'pink', 'purple', 'gold', 'silver', 'blonde',
}
ACTION_WORDS = {
    'run', 'running', 'walk', 'walking', 'jump', 'jumping', 'ride', 'riding',
    'fly', 'flying', 'swim', 'swimming', 'turn', 'turning', 'move', 'moving',
    'sit', 'sitting', 'stand', 'standing', 'fall', 'falling', 'climb', 'climbing',
    'dance', 'dancing', 'pack', 'packing', 'swing', 'swinging', 'crawl', 'crawling',
}
TEXTURE_WORDS = {
    'striped', 'spotted', 'furry', 'smooth', 'rough', 'shiny', 'matte',
}
MATERIAL_WORDS = {
    'wood', 'wooden', 'metal', 'metallic', 'plastic', 'glass', 'paper', 'stone',
    'fabric', 'cloth', 'leather',
}
STOPWORDS = {
    'a', 'an', 'the', 'that', 'this', 'these', 'those', 'is', 'are', 'was', 'were',
    'be', 'being', 'been', 'and', 'or', 'of', 'to', 'from', 'with', 'in', 'on',
    'at', 'by', 'for', 'into', 'onto', 'over', 'under', 'near', 'behind', 'front',
    'left', 'right', 'up', 'down', 'toward', 'towards', 'away', 'moving', 'motion',
}
DIRECTION_PATTERNS = (
    ('left to right', 'left_to_right'),
    ('right to left', 'right_to_left'),
    ('top to bottom', 'top_to_bottom'),
    ('bottom to top', 'bottom_to_top'),
    ('towards camera', 'towards_camera'),
    ('toward camera', 'towards_camera'),
    ('away from camera', 'away_from_camera'),
    ('to the left', 'left'),
    ('to the right', 'right'),
    ('to the top', 'up'),
    ('to the bottom', 'down'),
    ('moving left', 'left'),
    ('moving right', 'right'),
    ('moving up', 'up'),
    ('moving down', 'down'),
    ('towards', 'towards'),
    ('toward', 'towards'),
    ('away from', 'away'),
)
SPATIAL_PATTERNS = (
    'left of', 'right of', 'in front of', 'front of', 'behind', 'near',
    'next to', 'beside', 'between', 'under', 'over',
)


def clean_text(text):
    return re.sub(r'[^a-z0-9\s-]', ' ', text.lower()).strip()


def parse_query(expression):
    """Route lower-cased English tokens and matching phrases to the source lexicons.

    Direction and spatial phrases use substring matching in table order.
    Remaining non-stopwords are noun candidates, including unrecognized verbs.
    """
    clean = clean_text(expression)
    tokens = [token for token in clean.split() if token]

    colors = [token for token in tokens if token in COLOR_WORDS]
    actions = [token for token in tokens if token in ACTION_WORDS]
    textures = [token for token in tokens if token in TEXTURE_WORDS]
    materials = [token for token in tokens if token in MATERIAL_WORDS]

    directions = []
    for phrase, label in DIRECTION_PATTERNS:
        if phrase in clean:
            directions.append(label)

    spatial_relations = []
    for phrase in SPATIAL_PATTERNS:
        if phrase in clean:
            spatial_relations.append(phrase)

    matched = set(colors + actions + textures + materials)
    noun_tokens = [token for token in tokens if token not in STOPWORDS and token not in matched]
    nouns = []
    for token in noun_tokens:
        if token not in nouns:
            nouns.append(token)

    return {
        'nouns': nouns,
        'colors': colors,
        'textures': textures,
        'actions': actions,
        'movement_direction': directions,
        'materials': materials,
        'spatial_relations': spatial_relations,
    }


def build_prompts(parsed):
    """Return CLIP prompts and their (factor kind, source word or phrase) keys."""
    prompts = []
    prompt_meta = []

    for noun in parsed['nouns']:
        prompts.append(f'a photo of {noun}')
        prompt_meta.append(('noun', noun))
    for color in parsed['colors']:
        prompts.append(f'a photo of a {color} object')
        prompt_meta.append(('color', color))
    for texture in parsed['textures']:
        prompts.append(f'a photo of a {texture} object')
        prompt_meta.append(('texture', texture))
    for material in parsed['materials']:
        prompts.append(f'a photo of a {material} object')
        prompt_meta.append(('material', material))
    for relation in parsed['spatial_relations']:
        prompts.append(f'a photo of an object {relation} another object')
        prompt_meta.append(('spatial_relation', relation))
    for action in parsed['actions']:
        prompts.append(f'a photo of something {action}')
        prompt_meta.append(('action', action))

    return prompts, prompt_meta
