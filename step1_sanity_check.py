"""
Step 1 — Sanity check датасету Karlskrona
Перевіряє що всі 210 WAV файлів читаються нормально і немає битих кліпів.
"""

import os
import soundfile as sf
import numpy as np
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "karlskrona"
EXPECTED_SR = 48000
EXPECTED_MIN_DURATION = 21.0   # секунди
EXPECTED_MAX_DURATION = 21.2


def check_file(path: Path) -> dict:
    result = {
        "file": path.name,
        "ok": False,
        "error": None,
        "sr": None,
        "channels": None,
        "frames": None,
        "duration_s": None,
        "subtype": None,
        "has_nan": None,
        "has_inf": None,
        "all_zeros": None,
        "max_amp": None,
    }

    try:
        info = sf.info(path)
        result["sr"] = info.samplerate
        result["channels"] = info.channels
        result["frames"] = info.frames
        result["duration_s"] = round(info.duration, 4)
        result["subtype"] = info.subtype

        audio, sr = sf.read(path, dtype="float32")

        result["has_nan"] = bool(np.any(np.isnan(audio)))
        result["has_inf"] = bool(np.any(np.isinf(audio)))
        result["all_zeros"] = bool(np.all(audio == 0))
        result["max_amp"] = float(np.max(np.abs(audio)))
        result["ok"] = True

    except Exception as e:
        result["error"] = str(e)

    return result


def main():
    wav_files = sorted(DATASET_DIR.glob("*.wav"))

    print(f"Знайдено WAV файлів: {len(wav_files)}")
    print("=" * 60)

    results = [check_file(f) for f in wav_files]

    broken = [r for r in results if not r["ok"]]
    wrong_sr = [r for r in results if r["ok"] and r["sr"] != EXPECTED_SR]
    wrong_dur = [
        r for r in results
        if r["ok"] and not (EXPECTED_MIN_DURATION <= r["duration_s"] <= EXPECTED_MAX_DURATION)
    ]
    has_nan = [r for r in results if r["ok"] and r["has_nan"]]
    has_inf = [r for r in results if r["ok"] and r["has_inf"]]
    all_zeros = [r for r in results if r["ok"] and r["all_zeros"]]

    # --- Summary ---
    print(f"Всього файлів:          {len(results)}")
    print(f"Успішно прочитано:      {len([r for r in results if r['ok']])}")
    print(f"Битих / нечитабельних:  {len(broken)}")
    print(f"Неправильний SR:        {len(wrong_sr)}")
    print(f"Незвична тривалість:    {len(wrong_dur)}")
    print(f"Містять NaN:            {len(has_nan)}")
    print(f"Містять Inf:            {len(has_inf)}")
    print(f"Повністю нульові:       {len(all_zeros)}")

    ok_results = [r for r in results if r["ok"]]
    if ok_results:
        durations = [r["duration_s"] for r in ok_results]
        max_amps = [r["max_amp"] for r in ok_results]
        print()
        print("--- Статистика тривалості (секунди) ---")
        print(f"  min:  {min(durations):.4f}")
        print(f"  max:  {max(durations):.4f}")
        print(f"  mean: {np.mean(durations):.4f}")
        print()
        print("--- Статистика max amplitude ---")
        print(f"  min:  {min(max_amps):.6f}")
        print(f"  max:  {max(max_amps):.6f}")
        print(f"  mean: {np.mean(max_amps):.6f}")
        print(f"  subtypes: {set(r['subtype'] for r in ok_results)}")
        print(f"  sample rates: {set(r['sr'] for r in ok_results)}")
        print(f"  channels: {set(r['channels'] for r in ok_results)}")

    # --- Детальний вивід проблем ---
    if broken:
        print("\n[BROKEN FILES]")
        for r in broken:
            print(f"  {r['file']}: {r['error']}")

    if wrong_sr:
        print("\n[WRONG SAMPLE RATE]")
        for r in wrong_sr:
            print(f"  {r['file']}: sr={r['sr']}")

    if wrong_dur:
        print("\n[UNUSUAL DURATION]")
        for r in wrong_dur:
            print(f"  {r['file']}: {r['duration_s']}s")

    if has_nan:
        print("\n[HAS NaN]")
        for r in has_nan:
            print(f"  {r['file']}")

    if has_inf:
        print("\n[HAS Inf]")
        for r in has_inf:
            print(f"  {r['file']}")

    if all_zeros:
        print("\n[ALL ZEROS]")
        for r in all_zeros:
            print(f"  {r['file']}")

    print("\n" + "=" * 60)
    total_issues = len(broken) + len(wrong_sr) + len(wrong_dur) + len(has_nan) + len(has_inf) + len(all_zeros)
    if total_issues == 0:
        print("РЕЗУЛЬТАТ: Датасет чистий — усі файли OK")
    else:
        print(f"РЕЗУЛЬТАТ: Знайдено {total_issues} проблем(и) — деталі вище")


if __name__ == "__main__":
    main()
