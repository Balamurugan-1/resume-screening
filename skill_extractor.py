# skill_extractor.py
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict

SKILLS_PATH = Path(__file__).parent / "skills.json"

class SkillExtractor:
    def __init__(self, skills_path: Path = SKILLS_PATH):
        with open(skills_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # build alias -> canonical mapping
        self.alias_to_canon = {}
        for canon, aliases in raw.items():
            for a in aliases:
                self.alias_to_canon[a.lower()] = canon.lower()
        # order aliases longest-first to match multi-word aliases before substrings
        self.ordered_aliases = sorted(self.alias_to_canon.keys(), key=lambda x: -len(x))

    def extract(self, text: str) -> Dict[str, int]:
        if not text:
            return {}
        t = text.lower()
        counts = Counter()
        for alias in self.ordered_aliases:
            pattern = r"\b" + re.escape(alias) + r"\b"
            hits = re.findall(pattern, t)
            if hits:
                canon = self.alias_to_canon[alias]
                counts[canon] += len(hits)
                # remove matched occurrences to avoid double-counting overlapping aliases
                t = re.sub(pattern, " ", t)
        return dict(counts)

if __name__ == "__main__":
    se = SkillExtractor()
    sample = "Worked with PyTorch, pandas and numpy. Used Docker and AWS. Also experience with TensorFlow and TF."
    print(se.extract(sample))
