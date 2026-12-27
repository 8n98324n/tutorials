#!/usr/bin/env python3
"""One-Click Public Open-Source Downloader & Assembler for PsychAI_OmniDemo_v1.

Assembles a 100% RAW-DATA composite multimodal + statistical teaching dataset
(ZERO pre-extracted features) designed to demonstrate ALL 6 toolboxes in
PsychAI Studio Stage 4.

Usage:
    # 1) Public one-click download & assembly (works anywhere, no credentials needed):
    python download_data.py --output-dir ./data/PsychAI_OmniDemo_v1

    # 2) Fast lab-mirror pull (if you already have PsychAI_OmniDemo_v1 on HomeServer / 5090):
    python download_data.py --from-homeserver --output-dir ./data/PsychAI_OmniDemo_v1
    python download_data.py --from-5090 --output-dir ./data/PsychAI_OmniDemo_v1

Requirements:
    - Python 3.9+ with pandas, numpy, scipy (`pip install -r requirements.txt`)
    - `ffmpeg` on PATH (for transcoding CREMA-D .flv -> .mp4/.wav and KTH walking .avi -> .mp4)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List


EMOTION_MAP = {
    "ANG": ("Anger", "HighArousal", "HI", ["anger", "annoyance", "disapproval"]),
    "DIS": ("Disgust", "HighArousal", "HI", ["disgust", "disapproval"]),
    "FEA": ("Fear", "HighArousal", "HI", ["fear", "nervousness"]),
    "HAP": ("Happiness", "HighArousal", "HI", ["joy", "amusement", "excitement", "gratitude"]),
    "NEU": ("Neutral", "LowArousal", "XX", ["neutral"]),
    "SAD": ("Sadness", "LowArousal", "HI", ["sadness", "grief", "disappointment"]),
}


def fetch_file(url: str, dest: Path, timeout: int = 45) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 200:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "PsychAI-OmniDemo/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            dest.write_bytes(resp.read())
        return True
    except Exception as e:
        print(f"  [WARN] Failed {dest.name}: {e}", flush=True)
        return False


def parse_first_float(val) -> float:
    if val is None or str(val).strip() == "" or str(val).strip().lower() == "nan":
        return float("nan")
    s = str(val).strip().split(":")[0]
    try:
        return float(s)
    except ValueError:
        return float("nan")


def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        print("[ERROR] `ffmpeg` not found on PATH. Please install ffmpeg first.", file=sys.stderr)
        sys.exit(1)


def download_all_raw(raw_dir: Path, n_actors: int = 20) -> None:
    """Download all public open-source raw files into `raw_dir` (never auto-deleted)."""
    print(f"[1/4] Downloading open-source raw files into {raw_dir} ...", flush=True)
    tasks = []

    # 1. CREMA-D 20 actors x 6 emotions = 120 raw .flv clips (ODbL v1.0) + official metadata
    crema_media = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash"
    crema_raw = "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master"
    for aid in range(1001, 1001 + n_actors):
        for emo, (_, _, lvl, _) in EMOTION_MAP.items():
            fn = f"{aid}_IEO_{emo}_{lvl}.flv"
            tasks.append((f"{crema_media}/{fn}", raw_dir / "cremad" / fn))
    tasks.append((f"{crema_raw}/VideoDemographics.csv", raw_dir / "cremad_meta" / "VideoDemographics.csv"))
    tasks.append((f"{crema_raw}/processedResults/summaryTable.csv", raw_dir / "cremad_meta" / "summaryTable.csv"))

    # 2. PhysioNet BIDMC: 20 distinct subjects' RAW 125 Hz PPG + ECG + RESP CSVs (ODC-By v1.0)
    for i in range(1, n_actors + 1):
        fn = f"bidmc_{i:02d}_Signals.csv"
        tasks.append((f"https://physionet.org/files/bidmc/1.0.0/bidmc_csv/{fn}", raw_dir / "physio_bidmc" / fn))

    # 3. NeuroKit2 RAW 100 Hz EDA sensor stream (MIT)
    tasks.append((
        "https://raw.githubusercontent.com/neuropsychology/NeuroKit/master/data/bio_eventrelated_100hz.csv",
        raw_dir / "physio_nk" / "bio_eventrelated_100hz.csv",
    ))

    # 4. PhysioNet EEGMMIDB: 20 distinct subjects' RAW 64-ch EEG EDF files (ODC-By v1.0)
    for i in range(1, n_actors + 1):
        sid = f"S{i:03d}"
        tasks.append((
            f"https://physionet.org/files/eegmmidb/1.0.0/{sid}/{sid}R01.edf",
            raw_dir / "eeg_physionet" / f"{sid}R01.edf",
        ))

    # 5. Chips Thermal Face Dataset (raw thermal face images zip, ~6.2 MB)
    tasks.append((
        "https://github.com/dev-chip/chips-thermal-face-dataset/archive/refs/heads/master.zip",
        raw_dir / "thermal_raw" / "chips_thermal.zip",
    ))

    # 6. KTH Human Action Dataset - raw walking videos (~242 MB, 25 walkers)
    tasks.append((
        "https://www.csc.kth.se/cvap/actions/walking.zip",
        raw_dir / "gait_kth_raw" / "walking.zip",
    ))

    # 7. GoEmotions text narratives (Apache 2.0)
    tasks.append((
        "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/emotions.txt",
        raw_dir / "text_narratives" / "goemotions_labels.txt",
    ))
    tasks.append((
        "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/dev.tsv",
        raw_dir / "text_narratives" / "goemotions_dev.tsv",
    ))

    # 8. Raw Psychometrics & Textbook Statistical Benchmarks (Rdatasets / CRAN)
    tasks.append((
        "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/psych/bfi.csv",
        raw_dir / "psychometrics" / "bfi.csv",
    ))
    tasks.append((
        "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/nlme/MathAchieve.csv",
        raw_dir / "stats_textbook" / "MathAchieve.csv",
    ))
    tasks.append((
        "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/lme4/sleepstudy.csv",
        raw_dir / "stats_textbook" / "sleepstudy.csv",
    ))

    ok_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_file, u, d, 180 if d.suffix == ".zip" else 45): d for u, d in tasks}
        for fut in concurrent.futures.as_completed(futs):
            if fut.result():
                ok_count += 1
            if ok_count % 25 == 0 or ok_count == len(tasks):
                print(f"  Downloaded {ok_count}/{len(tasks)} files...", flush=True)

    # Optional: export lavaan/psychTools textbook SEM & Mediation CSVs if Rscript is installed
    rscript = shutil.which("Rscript")
    if rscript:
        st_dir = raw_dir / "stats_textbook"
        st_dir.mkdir(parents=True, exist_ok=True)
        r_code = (
            f'if(requireNamespace("lavaan", quietly=TRUE)){{'
            f'write.csv(lavaan::HolzingerSwineford1939, "{st_dir.as_posix()}/HolzingerSwineford1939.csv", row.names=FALSE);'
            f'write.csv(lavaan::PoliticalDemocracy, "{st_dir.as_posix()}/PoliticalDemocracy.csv", row.names=FALSE);'
            f'}};'
            f'if(requireNamespace("psychTools", quietly=TRUE)){{'
            f'data("epi.bfi", package="psychTools");'
            f'write.csv(epi.bfi, "{st_dir.as_posix()}/epi_bfi_depression_anxiety.csv", row.names=FALSE);'
            f'}}'
        )
        subprocess.run([rscript, "-e", r_code], check=False)


def assemble_dataset(raw_dir: Path, out_dir: Path, n_actors: int = 20) -> None:
    """Assemble 100% RAW PsychAI_OmniDemo_v1 from downloaded raw sources."""
    import numpy as np
    import pandas as pd

    print(f"[2/4] Assembling 100% RAW multimodal & biosignal folders into {out_dir} ...", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Video + Audio (CREMA-D)
    vid_dir = out_dir / "video_audio"
    vid_dir.mkdir(parents=True, exist_ok=True)
    flvs = sorted((raw_dir / "cremad").glob("*.flv"))
    actors = sorted({f.name.split("_")[0] for f in flvs})[:n_actors]
    actor_to_sid = {a: f"S{i+1:02d}" for i, a in enumerate(actors)}
    records: List[Dict] = []
    for flv in flvs:
        actor_id, _, emo_code, _ = flv.stem.split("_")
        if actor_id not in actor_to_sid:
            continue
        sid = actor_to_sid[actor_id]
        sample_id = f"{sid}_{emo_code}"
        mp4_out = vid_dir / f"{sample_id}.mp4"
        wav_out = vid_dir / f"{sample_id}.wav"
        if not mp4_out.exists():
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(flv),
                "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "16000", "-ac", "1", str(mp4_out),
            ], check=True)
        if not wav_out.exists():
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(flv),
                "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(wav_out),
            ], check=True)
        emo_name, arousal_grp, _, _ = EMOTION_MAP[emo_code]
        records.append({
            "sample_id": sample_id,
            "participant_id": sid,
            "orig_actor_id": actor_id,
            "orig_clip": flv.stem,
            "emotion_code": emo_code,
            "emotion_label": emo_name,
            "arousal_group": arousal_grp,
            "video_file": f"video_audio/{mp4_out.name}",
            "audio_file": f"video_audio/{wav_out.name}",
        })

    # 2. Transcripts (CREMA-D + GoEmotions)
    txt_dir = out_dir / "transcripts"
    txt_dir.mkdir(parents=True, exist_ok=True)
    labels = [l.strip() for l in (raw_dir / "text_narratives" / "goemotions_labels.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    l2i = {l: str(i) for i, l in enumerate(labels)}
    pools = {k: [] for k in EMOTION_MAP}
    with (raw_dir / "text_narratives" / "goemotions_dev.tsv").open(encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2 or len(p[0]) < 35 or len(p[0]) > 220 or "[NAME]" in p[0]:
                continue
            ids = set(p[1].split(","))
            for ec, (_, _, _, tlabs) in EMOTION_MAP.items():
                if any(l2i.get(t) in ids for t in tlabs) and len(pools[ec]) < 40:
                    pools[ec].append(p[0].strip())
    cnt = {k: 0 for k in EMOTION_MAP}
    t_rows = []
    for rec in records:
        ec = rec["emotion_code"]
        nar = pools[ec][cnt[ec] % len(pools[ec])] if pools[ec] else "It is eleven o'clock."
        cnt[ec] += 1
        (txt_dir / f"{rec['sample_id']}.txt").write_text(f"Spoken utterance: It's eleven o'clock. Reflection: {nar}", encoding="utf-8")
        t_rows.append({"sample_id": rec["sample_id"], "participant_id": rec["participant_id"], "emotion_label": rec["emotion_label"], "spoken_utterance": "It's eleven o'clock.", "reflection_text": nar})
    pd.DataFrame(t_rows).to_csv(txt_dir / "transcripts_all.csv", index=False, encoding="utf-8-sig")

    # 3. Gait RAW walking videos (KTH)
    gait_dir = out_dir / "gait"
    gait_dir.mkdir(parents=True, exist_ok=True)
    kth_zip = raw_dir / "gait_kth_raw" / "walking.zip"
    ext_dir = raw_dir / "gait_kth_raw" / "extracted"
    ext_dir.mkdir(parents=True, exist_ok=True)
    if kth_zip.exists() and not list(ext_dir.glob("*.avi")):
        with zipfile.ZipFile(kth_zip, "r") as zf:
            zf.extractall(ext_dir)
    for i in range(1, n_actors + 1):
        sid = f"S{i:02d}"
        cands = sorted(ext_dir.glob(f"person{i:02d}_walking_d1*.avi")) or sorted(ext_dir.glob(f"person{i:02d}_walking*.avi"))
        if cands:
            dst = gait_dir / f"{sid}_gait_walk.mp4"
            if not dst.exists():
                subprocess.run([
                    "ffmpeg", "-y", "-loglevel", "error", "-i", str(cands[0]), "-t", "6",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", "-an", str(dst),
                ], check=True)

    # 4. Thermal RAW close-up face images (Chips Thermal Face — selected via YOLO face bbox area)
    th_dir = out_dir / "thermal"
    th_dir.mkdir(parents=True, exist_ok=True)
    th_zip = raw_dir / "thermal_raw" / "chips_thermal.zip"
    if th_zip.exists():
        with zipfile.ZipFile(th_zip, "r") as zf:
            names_set = set(zf.namelist())
            scored = []
            for n in zf.namelist():
                if "/annotations_yolo_format/" in n and n.endswith(".txt"):
                    lines = [l.strip() for l in zf.read(n).decode("utf-8", errors="ignore").splitlines() if l.strip()]
                    if len(lines) == 1 and len(lines[0].split()) >= 5:
                        cx, cy, bw, bh = map(float, lines[0].split()[1:5])
                        if bw >= 0.22 and bh >= 0.28 and 0.2 <= cx <= 0.8 and 0.15 <= cy <= 0.75:
                            img_n = f"chips-thermal-face-dataset-master/images/{Path(n).stem}.jpeg"
                            if img_n in names_set:
                                scored.append((bw * bh, img_n))
            scored.sort(reverse=True)
            step = max(1, min(len(scored), 120) // n_actors)
            picked = [img_n for _, img_n in scored[:120:step][:n_actors]]
            for i, name in enumerate(picked, 1):
                (th_dir / f"S{i:02d}_thermal_raw{Path(name).suffix.lower()}").write_bytes(zf.read(name))

    # 5. Cardiac RAW 125 Hz PPG + ECG (PhysioNet BIDMC)
    card_dir = out_dir / "cardiac_hrv"
    card_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, n_actors + 1):
        sid = f"S{i:02d}"
        src_csv = raw_dir / "physio_bidmc" / f"bidmc_{i:02d}_Signals.csv"
        if src_csv.exists():
            df = pd.read_csv(src_csv, nrows=7500)
            df.columns = [c.strip() for c in df.columns]
            pd.DataFrame({
                "pid": sid,
                "time_sec": df["Time [s]"],
                "ppg_pleth": df["PLETH"] if "PLETH" in df.columns else df.iloc[:, 2],
                "ecg_lead_ii": df["II"] if "II" in df.columns else df.iloc[:, -1],
                "ecg_lead_v": df["V"] if "V" in df.columns else df.iloc[:, 3],
                "resp_signal": df["RESP"] if "RESP" in df.columns else df.iloc[:, 1],
            }).to_csv(card_dir / f"{sid}_ppg_ecg_raw_125hz.csv", index=False)

    # 6. EDA RAW 100 Hz microsiemens (NeuroKit2)
    eda_dir = out_dir / "eda_gsr"
    eda_dir.mkdir(parents=True, exist_ok=True)
    nk_csv = raw_dir / "physio_nk" / "bio_eventrelated_100hz.csv"
    if nk_csv.exists():
        df_ev = pd.read_csv(nk_csv)
        seg = len(df_ev) // n_actors
        for i in range(n_actors):
            sid = f"S{i+1:02d}"
            sub = df_ev.iloc[i * seg : (i + 1) * seg].reset_index(drop=True)
            pd.DataFrame({
                "pid": sid,
                "time_sec": [round(k / 100.0, 3) for k in range(len(sub))],
                "eda_microsiemens": sub["EDA"].round(6),
            }).to_csv(eda_dir / f"{sid}_eda_raw_100hz.csv", index=False)

    # 7. EEG RAW 64-ch EDF (PhysioNet EEGMMIDB)
    eeg_dir = out_dir / "eeg"
    eeg_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, n_actors + 1):
        src_edf = raw_dir / "eeg_physionet" / f"S{i:03d}R01.edf"
        if src_edf.exists():
            shutil.copy2(src_edf, eeg_dir / f"S{i:02d}_eeg_raw.edf")

    # 8. Psychometrics RAW Likert items (psych::bfi, N=500, 0 pre-computed totals)
    bfi_csv = raw_dir / "psychometrics" / "bfi.csv"
    if bfi_csv.exists():
        bfi = pd.read_csv(bfi_csv)
        item_cols = [f"{t}{k}" for t in ("A", "C", "E", "N", "O") for k in range(1, 6)]
        clean = bfi.dropna(subset=item_cols + ["gender", "age"]).head(500).copy().reset_index(drop=True)
        clean.insert(0, "participant_id", [f"S{i+1:03d}" for i in range(len(clean))])
        clean[["participant_id", "gender", "education", "age"] + item_cols].to_csv(
            out_dir / "questionnaire_items.csv", index=False, encoding="utf-8-sig"
        )

    # 9. Textbook Statistical Benchmarks (stats_benchmarks/)
    st_out = out_dir / "stats_benchmarks"
    st_out.mkdir(parents=True, exist_ok=True)
    st_src = raw_dir / "stats_textbook"
    if (st_src / "MathAchieve.csv").exists():
        ma = pd.read_csv(st_src / "MathAchieve.csv")
        if "rownames" in ma.columns:
            ma = ma.drop(columns=["rownames"])
        ma.to_csv(st_out / "hlm_multilevel_math_achieve_full.csv", index=False, encoding="utf-8-sig")
        ma[ma["School"].isin(ma["School"].unique()[:40])].to_csv(st_out / "hlm_multilevel_math_achieve_40schools.csv", index=False, encoding="utf-8-sig")
    if (st_src / "sleepstudy.csv").exists():
        slp = pd.read_csv(st_src / "sleepstudy.csv")
        if "rownames" in slp.columns:
            slp = slp.drop(columns=["rownames"])
        slp.to_csv(st_out / "lmm_longitudinal_sleepstudy.csv", index=False, encoding="utf-8-sig")
    for src_name, dst_name in [
        ("HolzingerSwineford1939.csv", "sem_cfa_holzinger1939.csv"),
        ("PoliticalDemocracy.csv", "sem_latent_political_democracy.csv"),
        ("epi_bfi_depression_anxiety.csv", "mediation_hierreg_epi_bfi.csv"),
    ]:
        if (st_src / src_name).exists():
            shutil.copy2(st_src / src_name, st_out / dst_name)

    # 10. Master Metadata (RAW design + raw human rater annotations + raw file links only)
    demo_map = {str(r["ActorID"]): r.to_dict() for _, r in pd.read_csv(raw_dir / "cremad_meta" / "VideoDemographics.csv").iterrows()}
    sum_map = {str(r["FileName"]): r.to_dict() for _, r in pd.read_csv(raw_dir / "cremad_meta" / "summaryTable.csv").iterrows()}
    m_rows = []
    for rec in records:
        dm = demo_map.get(rec["orig_actor_id"], {})
        sm = sum_map.get(rec["orig_clip"], {})
        sid = rec["participant_id"]
        mm_lvl = parse_first_float(sm.get("MultiModalLevel"))
        m_rows.append({
            **rec,
            "actor_age": dm.get("Age", np.nan),
            "actor_sex": dm.get("Sex", ""),
            "actor_race": dm.get("Race", ""),
            "rater_voice_vote": sm.get("VoiceVote", ""),
            "rater_face_vote": sm.get("FaceVote", ""),
            "rater_multimodal_vote": sm.get("MultiModalVote", ""),
            "rater_voice_intensity": parse_first_float(sm.get("VoiceLevel")),
            "rater_face_intensity": parse_first_float(sm.get("FaceLevel")),
            "rater_multimodal_intensity": mm_lvl,
            "dv_intensity": mm_lvl,
            "transcript_file": f"transcripts/{rec['sample_id']}.txt",
            "gait_video_file": f"gait/{sid}_gait_walk.mp4",
            "thermal_image_file": f"thermal/{sid}_thermal_raw.jpeg",
            "cardiac_raw_file": f"cardiac_hrv/{sid}_ppg_ecg_raw_125hz.csv",
            "eda_raw_file": f"eda_gsr/{sid}_eda_raw_100hz.csv",
            "eeg_raw_file": f"eeg/{sid}_eeg_raw.edf",
        })
    pd.DataFrame(m_rows).to_csv(out_dir / "master_metadata.csv", index=False, encoding="utf-8-sig")
    print(f"[3/4] Assembled {len(m_rows)} trials + all raw modalities successfully!", flush=True)


def pull_from_mirror(mirror: str, out_dir: Path) -> None:
    """Fast rsync pull from internal unified dataset warehouse (HomeServer or RTX 5090)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    src = (
        "ivan@192.168.1.10:/home/ivan/Datasets/PsychAI_OmniDemo_v1/"
        if mirror == "homeserver"
        else "gpu_remote:/mnt/usb/Dataset/PsychAI_OmniDemo_v1/"
    )
    print(f"[Mirror] Pulling pre-assembled PsychAI_OmniDemo_v1 from {src} -> {out_dir}", flush=True)
    subprocess.run(["rsync", "-avz", src, str(out_dir) + "/"], check=True)
    print("[Mirror] Done!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-Click Downloader & Assembler for PsychAI_OmniDemo_v1 (100% Raw Data)")
    parser.add_argument("--output-dir", type=Path, default=Path("./data/PsychAI_OmniDemo_v1"), help="Target directory for assembled dataset (keep outside Git repo!)")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Directory to permanently preserve raw downloads (default: <output-dir>/../_raw_sources)")
    parser.add_argument("--from-homeserver", action="store_true", help="Fast pull from lab HomeServer unified storage")
    parser.add_argument("--from-5090", action="store_true", help="Fast pull from lab RTX 5090 unified storage")
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    if args.from_homeserver:
        pull_from_mirror("homeserver", out_dir)
        return
    if args.from_5090:
        pull_from_mirror("5090", out_dir)
        return

    check_ffmpeg()
    raw_dir = (args.raw_dir or (out_dir.parent / "_raw_sources")).resolve()
    download_all_raw(raw_dir)
    assemble_dataset(raw_dir, out_dir)
    print(f"\n[4/4] ALL DONE! Link this folder in PsychAI Studio Stage 3:\n  {out_dir}", flush=True)


if __name__ == "__main__":
    main()
