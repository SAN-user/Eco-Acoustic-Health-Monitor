"""
Phase 4: Prepare Expanded Evaluation Dataset for Distractors and Non-Target Sounds
Downloads authentic open-access recordings from ESC-50 / Freesound (CC-BY 3.0) for:
  - Domestic Cats & Dogs
  - Poultry (Rooster, Hen)
  - Non-Target Wild Birds (Chirping birds)
  - Farm Mammals (Cow, Sheep)
Saves into isolated dataset/phase4_evaluation/distractors/
Generates ATTRIBUTION.md and metadata.json.
Leaves existing dataset/ directories 100% untouched.
"""

import json
import os
import sys
import urllib.request
from pathlib import Path
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
DISTRACTOR_DIR = BASE_DIR / "dataset" / "phase4_evaluation" / "distractors"
ATTRIBUTION_FILE = DISTRACTOR_DIR / "ATTRIBUTION.md"
METADATA_FILE = DISTRACTOR_DIR / "metadata.json"

ESC50_BASE_URL = "https://raw.githubusercontent.com/karoldvl/ESC-50/master/audio/"

DISTRACTOR_SPECS = [
    # Domestic Cats
    {"filename": "cat_1-34094-A-5.wav", "url": ESC50_BASE_URL + "1-34094-A-5.wav", "category": "domestic_animal", "subcategory": "cat_meow", "src_file": "34094", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 34094)"},
    {"filename": "cat_1-47819-A-5.wav", "url": ESC50_BASE_URL + "1-47819-A-5.wav", "category": "domestic_animal", "subcategory": "cat_meow", "src_file": "47819", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 47819)"},
    {"filename": "cat_1-56380-A-5.wav", "url": ESC50_BASE_URL + "1-56380-A-5.wav", "category": "domestic_animal", "subcategory": "cat_meow", "src_file": "56380", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 56380)"},

    # Domestic Dogs
    {"filename": "dog_1-100032-A-0.wav", "url": ESC50_BASE_URL + "1-100032-A-0.wav", "category": "domestic_animal", "subcategory": "dog_bark", "src_file": "100032", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 100032)"},
    {"filename": "dog_1-110389-A-0.wav", "url": ESC50_BASE_URL + "1-110389-A-0.wav", "category": "domestic_animal", "subcategory": "dog_bark", "src_file": "110389", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 110389)"},
    {"filename": "dog_1-30226-A-0.wav", "url": ESC50_BASE_URL + "1-30226-A-0.wav", "category": "domestic_animal", "subcategory": "dog_bark", "src_file": "30226", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 30226)"},

    # Poultry (Rooster, Hen)
    {"filename": "poultry_rooster_1-26806-A-1.wav", "url": ESC50_BASE_URL + "1-26806-A-1.wav", "category": "poultry", "subcategory": "rooster_crow", "src_file": "26806", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 26806)"},
    {"filename": "poultry_rooster_1-27724-A-1.wav", "url": ESC50_BASE_URL + "1-27724-A-1.wav", "category": "poultry", "subcategory": "rooster_crow", "src_file": "27724", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 27724)"},
    {"filename": "poultry_hen_1-18074-A-6.wav", "url": ESC50_BASE_URL + "1-18074-A-6.wav", "category": "poultry", "subcategory": "hen_cluck", "src_file": "18074", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 18074)"},
    {"filename": "poultry_hen_1-31251-A-6.wav", "url": ESC50_BASE_URL + "1-31251-A-6.wav", "category": "poultry", "subcategory": "hen_cluck", "src_file": "31251", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 31251)"},

    # Non-Target Wild Birds (Chirping Birds)
    {"filename": "nontarget_chirping_1-100038-A-14.wav", "url": ESC50_BASE_URL + "1-100038-A-14.wav", "category": "nontarget_bird", "subcategory": "chirping_birds", "src_file": "100038", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 100038)"},
    {"filename": "nontarget_chirping_1-34495-A-14.wav", "url": ESC50_BASE_URL + "1-34495-A-14.wav", "category": "nontarget_bird", "subcategory": "chirping_birds", "src_file": "34495", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 34495)"},
    {"filename": "nontarget_chirping_1-34497-A-14.wav", "url": ESC50_BASE_URL + "1-34497-A-14.wav", "category": "nontarget_bird", "subcategory": "chirping_birds", "src_file": "34497", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 34497)"},

    # Farm Mammals (Cow, Sheep)
    {"filename": "mammal_cow_1-16568-A-3.wav", "url": ESC50_BASE_URL + "1-16568-A-3.wav", "category": "farm_mammal", "subcategory": "cow_moo", "src_file": "16568", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 16568)"},
    {"filename": "mammal_sheep_1-121951-A-8.wav", "url": ESC50_BASE_URL + "1-121951-A-8.wav", "category": "farm_mammal", "subcategory": "sheep_bleat", "src_file": "121951", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 121951)"},
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=" * 80)
    print("STEP 1: PREPARING EXPANDED EVALUATION DATASET (DISTRACTORS)")
    print("=" * 80)

    DISTRACTOR_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = []

    for spec in DISTRACTOR_SPECS:
        dest = DISTRACTOR_DIR / spec["filename"]
        if not dest.exists() or dest.stat().st_size < 1024:
            print(f"   Downloading: {spec['filename']} from {spec['url'][:60]}...")
            try:
                urllib.request.urlretrieve(spec["url"], str(dest))
            except Exception as e:
                print(f"   ❌ Download error: {e}")
                continue

        # Verify readability
        try:
            info = sf.info(str(dest))
            item = dict(spec)
            item["duration_sec"] = round(info.duration, 2)
            item["samplerate"] = info.samplerate
            item["channels"] = info.channels
            downloaded.append(item)
            print(f"   ✓ Verified: {spec['filename']} ({info.duration:.1f}s, {info.samplerate}Hz, ch={info.channels})")
        except Exception as e:
            print(f"   ❌ Unreadable: {e}")
            if dest.exists():
                dest.unlink()

    print(f"\n[+] Total Distractor Audio Files Downloaded: {len(downloaded)}")

    # Write metadata.json
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(downloaded, f, indent=2)
    print(f"    Saved metadata: {METADATA_FILE}")

    # Write ATTRIBUTION.md
    with open(ATTRIBUTION_FILE, "w", encoding="utf-8") as f:
        f.write("# Phase 4 Expanded Evaluation Dataset Attribution\n\n")
        f.write("This directory contains real-world acoustic distractor recordings for evaluating pipeline robustness.\n")
        f.write("All audio files are sourced from ESC-50 / Freesound under Creative Commons CC-BY 3.0.\n\n")
        f.write("## Recording Details\n\n")
        f.write("| Filename | Category | Subcategory | Source File ID | License | Duration |\n")
        f.write("| :--- | :--- | :--- | :---: | :---: | :---: |\n")
        for d in sorted(downloaded, key=lambda x: (x["category"], x["filename"])):
            f.write(f"| `{d['filename']}` | `{d['category']}` | `{d['subcategory']}` | `{d['src_file']}` | {d['license']} | {d['duration_sec']}s |\n")
    print(f"    Saved attribution: {ATTRIBUTION_FILE}")

    print("\n" + "=" * 80)
    print("EXPANDED EVALUATION DATASET READY")
    print("=" * 80)


if __name__ == "__main__":
    main()
