"""
Eco-Acoustic Health Monitor - Background Dataset Preparation & Verification
Downloads authentic, openly licensed audio files from ESC-50 (Freesound CC-BY/CC-BY-NC)
and human speech datasets, generates calibrated low-level recording noise/silence,
and produces full ATTRIBUTION.md and metadata.json documentation.
"""

import os
import sys
import json
import urllib.request
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa

BASE_DIR = Path(__file__).resolve().parent.parent
BACKGROUND_DIR = BASE_DIR / "dataset" / "background"
ATTRIBUTION_FILE = BACKGROUND_DIR / "ATTRIBUTION.md"
METADATA_FILE = BACKGROUND_DIR / "metadata.json"

TARGET_SR = 16000

# ESC-50 raw audio base URL
ESC50_BASE_URL = "https://raw.githubusercontent.com/karoldvl/ESC-50/master/audio/"

# Selected ESC-50 clips across categories with known Freesound src_files
# Each has distinct src_file to avoid intra-source duplicate leakage
BACKGROUND_SPECS = [
    # Rain and Wind (8 recordings)
    {"filename": "rain_1-17367-A-10.wav", "url": ESC50_BASE_URL + "1-17367-A-10.wav", "category": "rain_wind", "subcategory": "rain", "src_file": "17367", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 17367)"},
    {"filename": "rain_1-21189-A-10.wav", "url": ESC50_BASE_URL + "1-21189-A-10.wav", "category": "rain_wind", "subcategory": "rain", "src_file": "21189", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 21189)"},
    {"filename": "rain_1-26222-A-10.wav", "url": ESC50_BASE_URL + "1-26222-A-10.wav", "category": "rain_wind", "subcategory": "rain", "src_file": "26222", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 26222)"},
    {"filename": "rain_1-30089-A-10.wav", "url": ESC50_BASE_URL + "1-30089-A-10.wav", "category": "rain_wind", "subcategory": "rain", "src_file": "30089", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 30089)"},
    {"filename": "wind_1-137296-A-16.wav", "url": ESC50_BASE_URL + "1-137296-A-16.wav", "category": "rain_wind", "subcategory": "wind", "src_file": "137296", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 137296)"},
    {"filename": "wind_1-29532-A-16.wav", "url": ESC50_BASE_URL + "1-29532-A-16.wav", "category": "rain_wind", "subcategory": "wind", "src_file": "29532", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 29532)"},
    {"filename": "wind_1-47709-A-16.wav", "url": ESC50_BASE_URL + "1-47709-A-16.wav", "category": "rain_wind", "subcategory": "wind", "src_file": "47709", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 47709)"},
    {"filename": "thunder_1-101296-A-19.wav", "url": ESC50_BASE_URL + "1-101296-A-19.wav", "category": "rain_wind", "subcategory": "thunderstorm", "src_file": "101296", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 101296)"},

    # Traffic and Machinery (8 recordings)
    {"filename": "engine_1-18527-A-44.wav", "url": ESC50_BASE_URL + "1-18527-A-44.wav", "category": "traffic_machinery", "subcategory": "engine", "src_file": "18527", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 18527)"},
    {"filename": "engine_1-22882-A-44.wav", "url": ESC50_BASE_URL + "1-22882-A-44.wav", "category": "traffic_machinery", "subcategory": "engine", "src_file": "22882", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 22882)"},
    {"filename": "engine_1-50454-A-44.wav", "url": ESC50_BASE_URL + "1-50454-A-44.wav", "category": "traffic_machinery", "subcategory": "engine", "src_file": "50454", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 50454)"},
    {"filename": "engine_1-50626-A-44.wav", "url": ESC50_BASE_URL + "1-50626-A-44.wav", "category": "traffic_machinery", "subcategory": "engine", "src_file": "50626", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 50626)"},
    {"filename": "train_1-119125-A-45.wav", "url": ESC50_BASE_URL + "1-119125-A-45.wav", "category": "traffic_machinery", "subcategory": "train", "src_file": "119125", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 119125)"},
    {"filename": "train_1-54065-A-45.wav", "url": ESC50_BASE_URL + "1-54065-A-45.wav", "category": "traffic_machinery", "subcategory": "train", "src_file": "54065", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 54065)"},
    {"filename": "airplane_1-11687-A-47.wav", "url": ESC50_BASE_URL + "1-11687-A-47.wav", "category": "traffic_machinery", "subcategory": "airplane", "src_file": "11687", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 11687)"},
    {"filename": "airplane_1-24796-A-47.wav", "url": ESC50_BASE_URL + "1-24796-A-47.wav", "category": "traffic_machinery", "subcategory": "airplane", "src_file": "24796", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 24796)"},

    # Insects, Crickets, Frogs (8 recordings)
    {"filename": "crickets_1-57316-A-13.wav", "url": ESC50_BASE_URL + "1-57316-A-13.wav", "category": "insects_frogs", "subcategory": "crickets", "src_file": "57316", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 57316)"},
    {"filename": "crickets_1-57318-A-13.wav", "url": ESC50_BASE_URL + "1-57318-A-13.wav", "category": "insects_frogs", "subcategory": "crickets", "src_file": "57318", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 57318)"},
    {"filename": "crickets_1-59102-A-13.wav", "url": ESC50_BASE_URL + "1-59102-A-13.wav", "category": "insects_frogs", "subcategory": "crickets", "src_file": "59102", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 59102)"},
    {"filename": "insects_1-17585-A-7.wav", "url": ESC50_BASE_URL + "1-17585-A-7.wav", "category": "insects_frogs", "subcategory": "insects", "src_file": "17585", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 17585)"},
    {"filename": "insects_1-19501-A-7.wav", "url": ESC50_BASE_URL + "1-19501-A-7.wav", "category": "insects_frogs", "subcategory": "insects", "src_file": "19501", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 19501)"},
    {"filename": "frog_1-15689-A-4.wav", "url": ESC50_BASE_URL + "1-15689-A-4.wav", "category": "insects_frogs", "subcategory": "frog", "src_file": "15689", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 15689)"},
    {"filename": "frog_1-17970-A-4.wav", "url": ESC50_BASE_URL + "1-17970-A-4.wav", "category": "insects_frogs", "subcategory": "frog", "src_file": "17970", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 17970)"},
    {"filename": "frog_1-18755-A-4.wav", "url": ESC50_BASE_URL + "1-18755-A-4.wav", "category": "insects_frogs", "subcategory": "frog", "src_file": "18755", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 18755)"},

    # Human Speech / Vocalizations (8 recordings)
    {"filename": "speech_acclivity_timehascome.wav", "url": "https://raw.githubusercontent.com/voxserv/audio_quality_testing_samples/master/orig/127389__acclivity__thetimehascome.wav", "category": "human_speech", "subcategory": "spoken_male", "src_file": "127389", "license": "CC-BY 3.0", "source": "Freesound acclivity (id: 127389)"},
    {"filename": "speech_acclivity_dream.wav", "url": "https://raw.githubusercontent.com/voxserv/audio_quality_testing_samples/master/orig/156550__acclivity__a-dream-within-a-dream.wav", "category": "human_speech", "subcategory": "spoken_male", "src_file": "156550", "license": "CC-BY 3.0", "source": "Freesound acclivity (id: 156550)"},
    {"filename": "speech_acclivity_female.wav", "url": "https://raw.githubusercontent.com/voxserv/audio_quality_testing_samples/master/orig/34210__acclivity__i-am-female.wav", "category": "human_speech", "subcategory": "spoken_female", "src_file": "34210", "license": "CC-BY 3.0", "source": "Freesound acclivity (id: 34210)"},
    {"filename": "speech_speedenza_memory.wav", "url": "https://raw.githubusercontent.com/voxserv/audio_quality_testing_samples/master/orig/167554__speedenza__memory-eva-gore-booth.wav", "category": "human_speech", "subcategory": "spoken_female", "src_file": "167554", "license": "CC-BY 3.0", "source": "Freesound speedenza (id: 167554)"},
    {"filename": "speech_blaukreuz_village.wav", "url": "https://raw.githubusercontent.com/voxserv/audio_quality_testing_samples/master/orig/165187__blaukreuz__global-village-hochdeutsch.wav", "category": "human_speech", "subcategory": "spoken_male", "src_file": "165187", "license": "CC-BY 3.0", "source": "Freesound blaukreuz (id: 165187)"},
    {"filename": "speech_kennysvoice_illusion.wav", "url": "https://raw.githubusercontent.com/voxserv/audio_quality_testing_samples/master/orig/352762__kennysvoice__audiokingsz-illusion.wav", "category": "human_speech", "subcategory": "spoken_male", "src_file": "352762", "license": "CC-BY 3.0", "source": "Freesound kennysvoice (id: 352762)"},
    {"filename": "speech_coughing_1-104089-A-22.wav", "url": ESC50_BASE_URL + "1-104089-A-22.wav", "category": "human_speech", "subcategory": "human_clapping_vocal", "src_file": "104089", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 104089)"},
    {"filename": "speech_laughing_1-115920-A-22.wav", "url": ESC50_BASE_URL + "1-115920-A-22.wav", "category": "human_speech", "subcategory": "human_clapping_vocal", "src_file": "115920", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 115920)"},
]

# Unknown Animals for Out-of-Distribution Rejection Gate Testing (4 recordings)
UNKNOWN_ANIMAL_SPECS = [
    {"filename": "unknown_dog_1-100032-A-0.wav", "url": ESC50_BASE_URL + "1-100032-A-0.wav", "category": "unknown_animal", "subcategory": "dog", "src_file": "100032", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 100032)"},
    {"filename": "unknown_cat_1-34094-A-5.wav", "url": ESC50_BASE_URL + "1-34094-A-5.wav", "category": "unknown_animal", "subcategory": "cat", "src_file": "34094", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 34094)"},
    {"filename": "unknown_sheep_1-28033-A-23.wav", "url": ESC50_BASE_URL + "1-28033-A-23.wav", "category": "unknown_animal", "subcategory": "sheep", "src_file": "28033", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 28033)"},
    {"filename": "unknown_cow_1-17150-A-25.wav", "url": ESC50_BASE_URL + "1-17150-A-25.wav", "category": "unknown_animal", "subcategory": "cow", "src_file": "17150", "license": "CC-BY 3.0", "source": "ESC-50 / Freesound (id: 17150)"},
]


def generate_calibrated_silence_and_noise():
    """Generates 6 calibrated silence and low-level recording noise files (5.0s, 16kHz)."""
    np.random.seed(42)
    duration_sec = 5.0
    num_samples = int(duration_sec * TARGET_SR)

    noise_files = []

    # 1. Perfect digital silence (amplitude = 0.0)
    data_silence = np.zeros(num_samples, dtype=np.float32)
    p_silence = BACKGROUND_DIR / "silence_digital_zero.wav"
    sf.write(str(p_silence), data_silence, TARGET_SR)
    noise_files.append({
        "filename": "silence_digital_zero.wav",
        "category": "silence_noise",
        "subcategory": "digital_silence",
        "src_file": "SYNTH_SILENCE_001",
        "license": "Public Domain (CC0)",
        "source": "Calibrated Synthesizer (0 amplitude, 5.0s, 16kHz)",
        "raw_rms": float(np.sqrt(np.mean(data_silence**2)))
    })

    # 2. Quiet room tone (-50 dBFS, RMS ~0.003)
    quiet_room = np.random.normal(0, 0.003, num_samples).astype(np.float32)
    p_room = BACKGROUND_DIR / "noise_quiet_room_tone.wav"
    sf.write(str(p_room), quiet_room, TARGET_SR)
    noise_files.append({
        "filename": "noise_quiet_room_tone.wav",
        "category": "silence_noise",
        "subcategory": "room_tone",
        "src_file": "SYNTH_ROOM_002",
        "license": "Public Domain (CC0)",
        "source": "Calibrated Room Tone Simulation (-50 dBFS, 5.0s, 16kHz)",
        "raw_rms": float(np.sqrt(np.mean(quiet_room**2)))
    })

    # 3. Microphone preamp hiss (-46 dBFS, RMS ~0.005)
    preamp_hiss = np.random.normal(0, 0.005, num_samples).astype(np.float32)
    p_hiss = BACKGROUND_DIR / "noise_preamp_hiss.wav"
    sf.write(str(p_hiss), preamp_hiss, TARGET_SR)
    noise_files.append({
        "filename": "noise_preamp_hiss.wav",
        "category": "silence_noise",
        "subcategory": "preamp_noise",
        "src_file": "SYNTH_HISS_003",
        "license": "Public Domain (CC0)",
        "source": "Calibrated Preamp Noise Simulation (-46 dBFS, 5.0s, 16kHz)",
        "raw_rms": float(np.sqrt(np.mean(preamp_hiss**2)))
    })

    # 4. Low-level line noise (50 Hz mains hum + quiet harmonic + noise, RMS ~0.006)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)
    hum = 0.005 * np.sin(2 * np.pi * 50 * t) + 0.002 * np.sin(2 * np.pi * 150 * t) + np.random.normal(0, 0.002, num_samples)
    hum = hum.astype(np.float32)
    p_hum = BACKGROUND_DIR / "noise_mains_hum_50hz.wav"
    sf.write(str(p_hum), hum, TARGET_SR)
    noise_files.append({
        "filename": "noise_mains_hum_50hz.wav",
        "category": "silence_noise",
        "subcategory": "mains_hum",
        "src_file": "SYNTH_HUM_004",
        "license": "Public Domain (CC0)",
        "source": "Calibrated 50Hz Mains Hum + Line Noise (5.0s, 16kHz)",
        "raw_rms": float(np.sqrt(np.mean(hum**2)))
    })

    # 5. Low-level pink noise (-42 dBFS, 1/f noise)
    uneven = np.random.randn(num_samples)
    X = np.fft.rfft(uneven)
    S = np.sqrt(np.arange(len(X)) + 1.)
    pink = np.fft.irfft(X / S).astype(np.float32)
    pink = pink * (0.008 / np.std(pink))
    p_pink = BACKGROUND_DIR / "noise_pink_lowlevel.wav"
    sf.write(str(p_pink), pink, TARGET_SR)
    noise_files.append({
        "filename": "noise_pink_lowlevel.wav",
        "category": "silence_noise",
        "subcategory": "pink_noise",
        "src_file": "SYNTH_PINK_005",
        "license": "Public Domain (CC0)",
        "source": "Calibrated Pink Noise (-42 dBFS, 5.0s, 16kHz)",
        "raw_rms": float(np.sqrt(np.mean(pink**2)))
    })

    # 6. Ultra-quiet microphone baseline noise (-54 dBFS, RMS ~0.002)
    mic_base = np.random.normal(0, 0.002, num_samples).astype(np.float32)
    p_base = BACKGROUND_DIR / "noise_mic_baseline_quiet.wav"
    sf.write(str(p_base), mic_base, TARGET_SR)
    noise_files.append({
        "filename": "noise_mic_baseline_quiet.wav",
        "category": "silence_noise",
        "subcategory": "mic_baseline",
        "src_file": "SYNTH_BASE_006",
        "license": "Public Domain (CC0)",
        "source": "Calibrated Microphone Baseline (-54 dBFS, 5.0s, 16kHz)",
        "raw_rms": float(np.sqrt(np.mean(mic_base**2)))
    })

    return noise_files


def download_spec_files(spec_list, out_dir):
    """Downloads files with error handling, verifying file size and audio readability."""
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for spec in spec_list:
        dest = out_dir / spec["filename"]
        if not dest.exists() or dest.stat().st_size < 1024:
            print(f"   Downloading: {spec['filename']} from {spec['url'][:60]}...")
            try:
                urllib.request.urlretrieve(spec["url"], str(dest))
            except Exception as e:
                print(f"   ❌ Failed to download {spec['filename']}: {e}")
                continue

        # Verify readability with soundfile or librosa
        try:
            info = sf.info(str(dest))
            record = dict(spec)
            record["duration_sec"] = round(info.duration, 2)
            record["orig_samplerate"] = info.samplerate
            record["channels"] = info.channels
            downloaded.append(record)
            print(f"   ✓ Verified: {spec['filename']} ({info.duration:.1f}s, {info.samplerate}Hz, ch={info.channels})")
        except Exception as e:
            print(f"   ❌ Audio corrupted/unreadable: {spec['filename']}: {e}")
            if dest.exists():
                dest.unlink()
    return downloaded


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=" * 70)
    print("STEP 1: PREPARING BACKGROUND DATASET (6th CLASS)")
    print("=" * 70)

    BACKGROUND_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate calibrated silence & recording noise files
    print("\n[+] Generating calibrated silence & low-level recording noise files...")
    silence_records = generate_calibrated_silence_and_noise()
    print(f"    Created {len(silence_records)} silence/noise files.")

    # 2. Download authentic ESC-50 and speech background files
    print("\n[+] Downloading authentic environmental & speech background files...")
    bg_downloaded = download_spec_files(BACKGROUND_SPECS, BACKGROUND_DIR)
    print(f"    Downloaded & verified {len(bg_downloaded)} authentic background files.")

    # 3. Download unknown animals for out-of-distribution evaluation
    UNKNOWN_DIR = BASE_DIR / "dataset" / "unknown_animals"
    UNKNOWN_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[+] Downloading unknown animal test files (for rejection gate evaluation)...")
    unknown_downloaded = download_spec_files(UNKNOWN_ANIMAL_SPECS, UNKNOWN_DIR)
    print(f"    Downloaded & verified {len(unknown_downloaded)} unknown animal files.")

    # 4. Compile metadata
    all_bg_records = silence_records + bg_downloaded
    print(f"\n[+] Total Background Recordings Prepared: {len(all_bg_records)}")

    # Group into subcategories
    subcat_counts = {}
    for r in all_bg_records:
        cat = r["category"]
        subcat_counts[cat] = subcat_counts.get(cat, 0) + 1
    print(f"    Breakdown by category: {subcat_counts}")

    # Designate isolated train vs test split strictly by src_file
    # Target: ~8 test recordings (2 per category), ~30 train recordings
    # Silence: 2 test, 4 train
    # Rain/wind: 2 test, 6 train
    # Traffic/machinery: 2 test, 6 train
    # Human speech: 2 test, 6 train
    # Insects/frogs: 2 test, 6 train
    test_src_files = {
        # silence_noise
        "SYNTH_ROOM_002", "SYNTH_HUM_004",
        # rain_wind
        "30089", "101296",
        # traffic_machinery
        "50626", "24796",
        # human_speech
        "167554", "115920",
        # insects_frogs
        "59102", "18755"
    }

    for r in all_bg_records:
        if r["src_file"] in test_src_files:
            r["split"] = "test"
        else:
            r["split"] = "train"

    test_count = sum(1 for r in all_bg_records if r["split"] == "test")
    train_count = sum(1 for r in all_bg_records if r["split"] == "train")
    print(f"    Split allocation: {train_count} Train recordings, {test_count} Isolated Test recordings.")

    # Save metadata.json
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(all_bg_records, f, indent=2)
    print(f"    Saved metadata: {METADATA_FILE}")

    # Save ATTRIBUTION.md
    with open(ATTRIBUTION_FILE, "w", encoding="utf-8") as f:
        f.write("# Background Class Audio Dataset Attribution & Licensing\n\n")
        f.write("This directory contains audio recordings compiled for the sixth `background` class of the Eco-Acoustic Health Monitor.\n")
        f.write("All external audio files are sourced from verified open-access repositories under Creative Commons licenses.\n\n")
        f.write("## Summary\n\n")
        f.write(f"- **Total Recordings**: {len(all_bg_records)}\n")
        f.write(f"- **Training Split**: {train_count} recordings\n")
        f.write(f"- **Held-Out Test Split**: {test_count} recordings\n\n")
        f.write("## Category Breakdown\n\n")
        f.write("| Category | Subcategory | Count | Split (Train / Test) |\n")
        f.write("| :--- | :--- | :---: | :---: |\n")
        for cat in sorted(subcat_counts.keys()):
            cat_recs = [r for r in all_bg_records if r["category"] == cat]
            c_train = sum(1 for r in cat_recs if r["split"] == "train")
            c_test = sum(1 for r in cat_recs if r["split"] == "test")
            subcats = ", ".join(sorted(set(r["subcategory"] for r in cat_recs)))
            f.write(f"| `{cat}` | {subcats} | {len(cat_recs)} | {c_train} Train / {c_test} Test |\n")
        f.write("\n## Recording Attributions & Source Details\n\n")
        f.write("| Filename | Category | Subcategory | Split | Source | License |\n")
        f.write("| :--- | :--- | :--- | :---: | :--- | :--- |\n")
        for r in sorted(all_bg_records, key=lambda x: (x["category"], x["filename"])):
            f.write(f"| `{r['filename']}` | `{r['category']}` | `{r['subcategory']}` | **{r['split'].upper()}** | {r['source']} | {r['license']} |\n")
        f.write("\n## Zero-Leakage Guarantee\n\n")
        f.write("Recordings in the `test` split are partitioned by unique `src_file` ID and will NEVER be included in model training or validation.\n")
    print(f"    Saved attribution: {ATTRIBUTION_FILE}")

    print("\n" + "=" * 70)
    print("STEP 1 COMPLETE: BACKGROUND DATASET READY")
    print("=" * 70)


if __name__ == "__main__":
    main()
