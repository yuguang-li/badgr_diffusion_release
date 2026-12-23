ROOM_KEYS = {
    'Living Room': ['living', 'iving'],
    'Kitchen': ['kitch'],
    'Bedroom': ['bed', 'study', 'gam', 'primary', 'second', 'bonus', 'office'],
    'Bathroom': ['bath', 'shower', 'toil'],
    'Balcony': ['balc', 'patio', 'deck', 'outdoor', 'yard'],
    'Garage': ['gara'],
    'Dining Room': ['din', 'fam', 'media'],
    'Basement': ['base'],
    'Closet': ['stora', 'closet', 'laund', 'pantry', 'util'],
    'Front Door': [],
    'Interior Door': [],
    'Window': [],
    'Unknown': []
}

ROOM_KEYS_ORDER = {
    'Living Room': 1,
    'Garage': 2,
    'Basement': 3,
    'Kitchen': 4,
    'Dining Room': 5,
    'Bedroom': 6,
    'Bathroom': 7,
    'Balcony': 8,
    'Entrance': 9,
    'Closet': 10,
}

# Study Room is mapped to Bedroom.
ROOM_CLASS = {
    'Living Room': 1,
    'Kitchen': 2,
    'Bedroom': 3,
    'Bathroom': 4,
    'Balcony': 5,
    'Entrance': 6,
    'Dining Room': 7,
    'Basement': 8,
    'Garage': 9,
    'Closet': 10,
    'Front Door': 11,
    'Interior Door': 12,
    'Window': 13,
    'Opening': 14,
    'Unknown': 15
}
ID_COLOR = {
    1: '#EE4D4D',
    2: '#C67C7B',
    3: '#FFD274',
    4: '#BEBEBE',
    5: '#BFE3E8',
    6: '#7BA779',
    7: '#E87A90',
    8: '#FF8C69',
    9: '#FF8C69',
    10: '#1F849B',
    11: '#727171',
    12: '#D3A2C7',
    13: '#1F849B',
    14: '#785A67',
    15: '#785A67',
}
STORE_SAMPLE_START_IDX = 29
