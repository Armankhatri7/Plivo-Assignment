import json
import random
import os
from faker import Faker

# Initialize Faker
fake = Faker()

# Configuration
OUTPUT_DIR = "data"
TRAIN_SIZE = 800
DEV_SIZE = 200

# STT Artifact Mappings
# STT often converts special characters to spoken words
CHAR_TO_SPOKEN = {
    ".": " dot ",
    "@": " at ",
    "-": " ",
    "_": " underscore ",
    ":": " ",
    "(": " ",
    ")": " ",
    ",": " ",
    "?": "",
    "!": ""
}

# Number to word mapping for simple digits
DIGIT_MAP = {
    '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
    '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine'
}

def clean_text(text):
    """
    Simulates STT noise:
    1. Lowercase everything.
    2. Replace special chars (@ -> at).
    3. Remove punctuation.
    4. Collapse multiple spaces.
    """
    text = text.lower()
    
    # Replace characters with spoken equivalents
    for char, spoken in CHAR_TO_SPOKEN.items():
        text = text.replace(char, spoken)
    
    # Helper to spell out digits occasionally (simple simulation)
    # Real STT is inconsistent, so we mix it up
    noisy_chars = []
    for char in text:
        if char.isdigit() and random.random() > 0.5:
            noisy_chars.append(f" {DIGIT_MAP[char]} ")
        else:
            noisy_chars.append(char)
            
    text = "".join(noisy_chars)
    
    # Clean up whitespace
    return " ".join(text.split())

def generate_entry(id_num):
    """
    Generates a single training example with valid offsets for noisy text.
    """
    # We build the sentence piece by piece to track offsets accurately
    # format: (text_segment, entity_label_or_None)
    segments = []
    
    # 1. Randomly decide what entities to include in this sentence
    # We use templates to make the sentence sound natural
    
    templates = [
        # Single entity templates
        [("my email is ", None), ("EMAIL", "EMAIL")],
        [("contact me at ", None), ("PHONE", "PHONE")],
        [("i live in ", None), ("CITY", "CITY")],
        [("my name is ", None), ("NAME", "PERSON_NAME")],
        [("the date is ", None), ("DATE", "DATE")],
        [("use credit card ", None), ("CC", "CREDIT_CARD")],
        
        # Multi-entity templates
        [("hello my name is ", None), ("NAME", "PERSON_NAME"), (" and my email is ", None), ("EMAIL", "EMAIL")],
        [("please charge ", None), ("CC", "CREDIT_CARD"), (" on ", None), ("DATE", "DATE")],
        [("call ", None), ("NAME", "PERSON_NAME"), (" at ", None), ("PHONE", "PHONE")],
        [("meeting in ", None), ("CITY", "CITY"), (" on ", None), ("DATE", "DATE")],
        
        # No entity (Background noise)
        [("can you hear me now", None)],
        [("i need to go to the store", None)],
        [("what is the weather like", None)]
    ]
    
    selected_template = random.choice(templates)
    
    full_text = ""
    entities = []
    
    for item_type, label in selected_template:
        # Generate the raw content
        if label is None:
            raw_text = item_type # It's just filler text
        elif item_type == "EMAIL":
            raw_text = fake.email()
        elif item_type == "PHONE":
            raw_text = fake.phone_number()
        elif item_type == "CITY":
            raw_text = fake.city()
        elif item_type == "NAME":
            raw_text = fake.name()
        elif item_type == "DATE":
            raw_text = fake.date_this_year().strftime("%B %d %Y") # e.g. "January 01 2025"
        elif item_type == "CC":
            raw_text = fake.credit_card_number()
            
        # Apply STT Noise to this segment
        noisy_segment = clean_text(raw_text)
        
        # If this segment is an entity, record the start/end
        if label:
            start = len(full_text)
            # Add a space before if needed (unless start of string)
            if start > 0 and not full_text.endswith(" "):
                full_text += " "
                start += 1
                
            full_text += noisy_segment
            end = len(full_text)
            
            entities.append({
                "start": start,
                "end": end,
                "label": label
            })
        else:
            # Just filler text, add it
            if len(full_text) > 0 and not full_text.endswith(" "):
                full_text += " "
            full_text += noisy_segment

    return {
        "id": f"utt_{id_num:04d}",
        "text": full_text,
        "entities": entities
    }

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # Generate Data
    all_data = [generate_entry(i) for i in range(TRAIN_SIZE + DEV_SIZE)]
    
    train_data = all_data[:TRAIN_SIZE]
    dev_data = all_data[TRAIN_SIZE:]
    
    # Save to JSONL
    print(f"Generating {TRAIN_SIZE} train and {DEV_SIZE} dev examples...")
    
    with open(f"{OUTPUT_DIR}/train.jsonl", "w") as f:
        for entry in train_data:
            f.write(json.dumps(entry) + "\n")
            
    with open(f"{OUTPUT_DIR}/dev.jsonl", "w") as f:
        for entry in dev_data:
            f.write(json.dumps(entry) + "\n")
            
    print("Done! Data saved to data/train.jsonl and data/dev.jsonl")

if __name__ == "__main__":
    main()