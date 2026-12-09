# pipeline.py - Duy AI Lab, skill "dich-long-tieng-video-trung"
# Video tieng Trung (Douyin hoac file cua ban) -> sub Viet + giong doc Viet. 7 buoc, chay le duoc tung buoc,
# buoc nao da co file ket qua thi bo qua (tru khi them --lam-lai), khong tu xoa file trung gian.
#
# Chi dung cho video ban so huu hoac duoc phep dung lai. Dang lai video cua nguoi khac khi chua xin phep
# la vi pham ban quyen va quy dinh cua nen tang.
#
# Can: Python 3.10+, ffmpeg trong PATH, pip install yt-dlp faster-whisper vieneu opencv-python numpy soundfile
#
# Lenh:
#   python pipeline.py run <link|file.mp4> [--mode duyet|full] [--ten video_01]
#   python pipeline.py batch links.txt [--mode duyet|full]      (mac dinh duyet: dung sau buoc 5)
#   python pipeline.py tiep <video_01>                          (sau khi duyet: chay buoc 6, 7)
#   python pipeline.py sua-sub <video_01> <sub_moi.srt>         (thay sub, chay lai 5, 6, 7)
#   python pipeline.py sua-voice <video_01> --toc-do 1.1        (chay lai 6, 7)
#   python pipeline.py lech <video_01> <giay>                   (doi timing sub, vd -0.5 hoac 1.2; chay lai 5, 6, 7)
#   python pipeline.py kiem-dich <video_01>                     (kiem sub_viet.srt truoc khi burn)
#   python pipeline.py kiem-gpu                                 (kiem tra GPU cho FFmpeg, Whisper, VieNeu)
#   python pipeline.py buoc <download|clean|transcribe|translate|burn|tts|mux> <video_01|link>
#   Them --thiet-bi auto|gpu|cpu vao bat ky lenh nao de ep GPU hoac CPU.
import argparse, gc, json, os, re, shutil, site, subprocess, sys, time, wave
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GOC = Path.cwd()
INPUT, OUTPUT = GOC / "input", GOC / "output"
CAU_HINH = {
    "whisper_model": "small",          # tiny/base/small/medium; small hop may 8 GB khong GPU
    "giong": "Ngọc Huyền",              # giong nu Bac, giong doc tu nhien cua VieNeu v3 Turbo; de trong = tu tim giong nu Bac
    "toc_do": 1.0,
    "max_tu": 15,
    "cookies_trinh_duyet": "",          # vd "edge" hoac "chrome" neu Douyin bat dang nhap
    "vung_sub": None,                   # [tu, den] theo ti le chieu cao, vd [0.755, 0.81]: khai tay khi tu do sub cung khong ra
    "dich_nhan_tinh": True,             # quet va Viet hoa chu/nhan tieng Trung tinh tren khung hinh (bo qua chu chay danmaku)
    "thiet_bi": "auto",                 # auto (tu dung GPU neu co, tu lui ve CPU), gpu/cuda, hoac cpu
}
f_cfg = GOC / "cau_hinh.json"
if f_cfg.exists():
    CAU_HINH.update(json.loads(f_cfg.read_text(encoding="utf-8")))
LAM_LAI = False


# ---------- tien ich ----------
def thu_muc(ten):
    d = OUTPUT / ten
    (d / "srt").mkdir(parents=True, exist_ok=True)
    (d / "final").mkdir(parents=True, exist_ok=True)
    return d


def ghi_log(d, s):
    print(s)
    with open(d / "log.txt", "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}\n")


def chay(lenh, cwd=None):
    kq = subprocess.run(lenh, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if kq.returncode != 0:
        print(kq.stderr[-2000:])
        sys.exit(f"LOI khi chay: {' '.join(map(str, lenh[:4]))} ...")
    return kq.stdout


_CUDA_DLL_DA_THEM = False
_ENC_CACHE = {}


def _che_do_thiet_bi():
    v = str(CAU_HINH.get("thiet_bi", "auto") or "auto").strip().lower()
    if v in ("cpu", "off", "false", "0"):
        return "cpu"
    if v in ("gpu", "cuda", "on", "true", "1"):
        return "gpu"
    return "auto"


def _them_duong_dan_cuda_dll():
    """Tren Windows, them thu muc DLL CUDA cua torch / nvidia-* vao search path de faster-whisper (ctranslate2) tim thay."""
    global _CUDA_DLL_DA_THEM
    if _CUDA_DLL_DA_THEM or os.name != "nt":
        return
    _CUDA_DLL_DA_THEM = True
    roots = []
    try:
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        u = site.getusersitepackages()
        if u:
            roots.append(u)
    except Exception:
        pass
    dirs = []
    for r in roots:
        rp = Path(r)
        if not rp.is_dir():
            continue
        torch_lib = rp / "torch" / "lib"
        if torch_lib.is_dir():
            dirs.append(torch_lib)
        nv = rp / "nvidia"
        if nv.is_dir():
            for b in nv.glob("*/bin"):
                if b.is_dir():
                    dirs.append(b)
    cur_path = os.environ.get("PATH", "")
    seen = set()
    add_path = []
    for d in dirs:
        s = str(d.resolve())
        if s in seen:
            continue
        seen.add(s)
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(s)
            except OSError:
                pass
        if s.lower() not in cur_path.lower():
            add_path.append(s)
    if add_path:
        os.environ["PATH"] = os.pathsep.join(add_path) + os.pathsep + cur_path


def _chon_encoder_video():
    """Tu do encoder H.264 phan cung (NVENC / QSV / AMF) co chay that; khong co thi dung libx264 (CPU)."""
    che_do = _che_do_thiet_bi()
    if che_do in _ENC_CACHE:
        return _ENC_CACHE[che_do]
    cpu_enc = ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])
    if che_do == "cpu":
        _ENC_CACHE[che_do] = cpu_enc
        return cpu_enc
    try:
        kq = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, encoding="utf-8", errors="replace")
        ds_enc = kq.stdout
    except Exception:
        _ENC_CACHE[che_do] = cpu_enc
        return cpu_enc
    ung_vien = [
        ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "20", "-b:v", "0"]),
        ("h264_qsv", ["-c:v", "h264_qsv", "-preset", "faster", "-global_quality", "20"]),
        ("h264_amf", ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", "20", "-qp_p", "20"]),
    ]
    for ten_enc, tham_so in ung_vien:
        if ten_enc not in ds_enc:
            continue
        try:
            test = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.04",
                 "-frames:v", "1", "-pix_fmt", "yuv420p", *tham_so, "-f", "null", "-"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
            )
            if test.returncode == 0:
                _ENC_CACHE[che_do] = (ten_enc, tham_so)
                return _ENC_CACHE[che_do]
        except Exception:
            continue
    _ENC_CACHE[che_do] = cpu_enc
    return cpu_enc


def _chay_ffmpeg_video(dau_lenh, cuoi_lenh, cwd=None):
    """Chay ffmpeg voi encoder GPU (neu co), loi phan cung thi tu thu lai bang libx264."""
    ten_enc, enc_args = _chon_encoder_video()
    lenh = [*dau_lenh, *enc_args, *cuoi_lenh]
    if ten_enc == "libx264":
        chay(lenh, cwd=cwd)
        return ten_enc
    kq = subprocess.run(lenh, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if kq.returncode == 0:
        return ten_enc
    print(f"  CANH BAO: encoder GPU '{ten_enc}' loi, tu chuyen sang libx264 (CPU).")
    chay([*dau_lenh, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", *cuoi_lenh], cwd=cwd)
    return "libx264"


def _co_lo_tts(vram_gb=None):
    """Chon co lo infer_batch cho VieNeu GPU theo VRAM de tranh tran VRAM sang RAM he thong."""
    if vram_gb is None:
        try:
            import torch
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            else:
                vram_gb = 0.0
        except Exception:
            vram_gb = 0.0
    if vram_gb <= 4.5:
        return 4
    if vram_gb <= 8.5:
        return 8
    return 16


def kiem_gpu():
    """Kiem tra kha nang dung GPU cho ca 3 khau: FFmpeg encode, faster-whisper (CUDA), VieNeu TTS (PyTorch CUDA)."""
    print(f"Cau hinh thiet_bi: {CAU_HINH.get('thiet_bi', 'auto')} (che do: {_che_do_thiet_bi()})")
    ten_enc, _ = _chon_encoder_video()
    print(f"1. FFmpeg encode : {ten_enc} ({'GPU' if ten_enc != 'libx264' else 'CPU'})")

    _them_duong_dan_cuda_dll()
    try:
        import ctranslate2
        n_cuda = ctranslate2.get_cuda_device_count()
        if n_cuda > 0:
            print(f"2. faster-whisper: CUDA san sang ({n_cuda} GPU)")
        else:
            print("2. faster-whisper: CPU (khong thay GPU CUDA hoac thieu driver NVIDIA)")
    except Exception as e:
        print(f"2. faster-whisper: loi kiem tra ({e})")

    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            try:
                import transformers
                tf_ok = f"transformers {transformers.__version__}"
            except Exception:
                tf_ok = 'THIEU transformers (cai: pip install "transformers==4.57.6")'
            print(f"3. VieNeu TTS    : PyTorch CUDA ({gpu_name}, {vram:.1f} GB VRAM, lo {_co_lo_tts(vram)} cau) | {tf_ok}")
        else:
            print("3. VieNeu TTS    : CPU ONNX (torch da cai nhung torch.cuda.is_available()=False)")
    except ImportError:
        print("3. VieNeu TTS    : CPU ONNX (chua cai PyTorch CUDA; xem muc bat GPU trong SKILL.md)")


def da_co(f):
    if f.exists() and f.stat().st_size > 0 and not LAM_LAI:
        print(f"  Bo qua, da co {f.name}")
        return True
    return False


def do_dai(f):
    out = chay(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(f)])
    return float(json.loads(out)["format"]["duration"])


def kich_thuoc(f):
    out = chay(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(f)])
    s = json.loads(out)["streams"][0]
    return s["width"], s["height"]


def ten_moi():
    OUTPUT.mkdir(exist_ok=True)
    n = 1
    while (OUTPUT / f"video_{n:02d}").exists():
        n += 1
    return f"video_{n:02d}"


def goc_cua(ten):
    ds = sorted(INPUT.glob(f"{ten}.*"))
    if not ds:
        sys.exit(f"Khong thay video goc input/{ten}.*")
    return ds[0]


# ---------- SRT ----------
def doc_srt(f):
    khoi, ds = re.split(r"\r?\n\s*\r?\n", Path(f).read_text(encoding="utf-8-sig").strip()), []
    for k in khoi:
        dong = [x for x in k.splitlines() if x.strip()]
        m = next((i for i, x in enumerate(dong) if "-->" in x), None)
        if m is None:
            continue
        a, b = [t.strip() for t in dong[m].split("-->")]
        ds.append([giay(a), giay(b), " ".join(dong[m + 1:]).strip()])
    return ds


def giay(t):
    h, m, s = t.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def tg(x):
    x = max(0.0, x)
    h, m, s = int(x // 3600), int(x % 3600 // 60), x % 60
    return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s - int(s)) * 1000)) % 1000:03d}"


def ghi_srt(ds, f):
    Path(f).write_text("\n".join(f"{i}\n{tg(a)} --> {tg(b)}\n{t}\n" for i, (a, b, t) in enumerate(ds, 1)), encoding="utf-8")


# ---------- 7 buoc ----------
def download(link, ten):
    """1. Tai video ve input/<ten>.mp4 (hoac chep file co san cua ban)."""
    INPUT.mkdir(exist_ok=True)
    ra = INPUT / f"{ten}.mp4"
    if da_co(ra):
        return ra
    p = Path(link)
    if p.exists():
        shutil.copy2(p, ra)
        print(f"  Da chep file {p.name} -> input/{ra.name}")
        return ra
    lenh = [sys.executable, "-m", "yt_dlp", "-f", "bv*+ba/b", "--merge-output-format", "mp4", "-o", str(INPUT / f"{ten}.%(ext)s"), link]
    if CAU_HINH["cookies_trinh_duyet"]:
        lenh[3:3] = ["--cookies-from-browser", CAU_HINH["cookies_trinh_duyet"]]
    chay(lenh)
    if not ra.exists():
        sys.exit("yt-dlp chay xong nhung khong thay file mp4. Douyin co the bat dang nhap: dat cookies_trinh_duyet trong cau_hinh.json")
    return ra


def co_sub_cung(video):
    """Doan co sub cung: canh chu dam o 1/4 duoi khung hinh, lap lai o nhieu khung hinh. Tra ve (co_sub, y1, y2)."""
    import cv2, numpy as np
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    mat_do, hang = [], []
    for i in range(24):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (i + 0.5) / 24))
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        e = cv2.Canny(g, 100, 200)
        h = e.shape[0]
        duoi, giua = e[int(h * 0.68):int(h * 0.95)], e[int(h * 0.35):int(h * 0.62)]
        md_d, md_g = duoi.mean() / 255, giua.mean() / 255
        mat_do.append(md_d > 0.04 and md_d > 1.5 * md_g)
        hang.append(e.mean(axis=1) / 255)
    cap.release()
    if not mat_do:
        return False, 0, 0
    ti_le = sum(mat_do) / len(mat_do)
    if ti_le < 0.4:
        return False, 0, 0
    tb = np.mean([hang[i] for i, x in enumerate(mat_do) if x], axis=0)
    h = len(tb)
    vung = [y for y in range(int(h * 0.6), int(h * 0.97)) if tb[y] > 0.06]
    if not vung:
        return False, 0, 0
    y1, y2 = max(0, min(vung) - int(h * 0.01)), min(h, max(vung) + int(h * 0.01))
    return True, y1, y2


def clean(ten):
    """2. Co sub cung tieng Trung o duoi thi che vung do (lam mo), khong co thi chep nguyen."""
    d = thu_muc(ten)
    ra = d / "video_clean.mp4"
    if da_co(ra):
        return ra
    goc = goc_cua(ten)
    vs = CAU_HINH.get("vung_sub")
    if vs:
        # Thu that 02/12/2026 voi video Douyin that: sub nho nam o 76-81% chieu cao, nguoi dung che nua duoi khung hinh
        # nen ham tu do (so mat do net chu voi phan giua) bao "khong co sub". Khai vung_sub thi dung vung nay.
        h0 = kich_thuoc(goc)[1]
        co, y1, y2 = True, int(float(vs[0]) * h0), int(float(vs[1]) * h0)
    else:
        co, y1, y2 = co_sub_cung(goc)
    if not co:
        shutil.copy2(goc, ra)
        ghi_log(d, "clean: khong thay sub cung, chep nguyen video goc. Video CO sub Trung ma khong bi lam mo: "
                   "xem 1 khung hinh, khai \"vung_sub\": [tu, den] (ti le chieu cao) trong cau_hinh.json roi chay lai voi --lam-lai")
        return ra
    w, h = kich_thuoc(goc)
    cao = y2 - y1
    loc = f"[0:v]split[a][b];[b]crop={w}:{cao}:0:{y1},boxblur=20:2[m];[a][m]overlay=0:{y1},format=yuv420p[v]"
    enc = _chay_ffmpeg_video(
        ["ffmpeg", "-y", "-i", str(goc), "-filter_complex", loc, "-map", "[v]", "-map", "0:a?"],
        ["-c:a", "copy", str(ra)],
    )
    (d / "vung_sub.json").write_text(json.dumps({"y1": y1, "y2": y2, "h": h}), encoding="utf-8")  # de buoc 5 dat sub Viet de len
    ghi_log(d, f"clean: thay sub cung, lam mo vung y={y1}-{y2} (cao {cao}px / {h}px, {enc})")
    return ra


# ---------- nhan tinh tren khung hinh (bo qua chu chay danmaku) ----------
def _vung_cam_sub(d, h):
    """Tra ve (y1, y2) theo pixel cua vung sub loi thoai duoi day (neu co) de tranh quet trung."""
    f_vung = d / "vung_sub.json"
    if not f_vung.exists():
        return None
    v = json.loads(f_vung.read_text(encoding="utf-8"))
    pad = int(h * 0.015)
    return max(0, int(v["y1"]) - pad), min(h, int(v["y2"]) + pad)


def _loc_o_ung_vien(med_g, on_dinh, vung_cam_th=None):
    """Tim cac o chu tinh ung vien bang do tuong phan cuc bo + mat do net chu on dinh."""
    import cv2, numpy as np
    th, tw = med_g.shape
    ker7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    lrange = cv2.dilate(med_g, ker7) - cv2.erode(med_g, ker7)
    sx = np.abs(cv2.Sobel(med_g, cv2.CV_32F, 1, 0, ksize=3))
    sy = np.abs(cv2.Sobel(med_g, cv2.CV_32F, 0, 1, ksize=3))
    grad = np.maximum(sx, sy)
    m = ((lrange > 145) & (grad > 105) & (on_dinh > 0)).astype(np.uint8) * 255
    if vung_cam_th:
        m[vung_cam_th[0]:vung_cam_th[1], :] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    kx = max(5, int(tw * 0.018))
    ky = max(2, int(tw * 0.006))
    dil = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)), iterations=1)
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ds = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < tw * 0.055 or bw > tw * 0.90 or bh < th * 0.022 or bh > th * 0.16:
            continue
        if bw / max(1, bh) < 0.78:
            continue
        dens = float(m[y:y + bh, x:x + bw].mean()) / 255.0
        if dens < 0.20:
            continue
        ds.append([dens, x, y, x + bw, y + bh])
    # Gop cac o gan nhau tren cung hang
    ds.sort(key=lambda b: (b[2], b[1]))
    gop = []
    for dens, x1, y1, x2, y2 in ds:
        da_gop = False
        for g in gop:
            ov_y = min(y2, g[4]) - max(y1, g[2])
            min_h = min(y2 - y1, g[4] - g[2])
            gap_x = max(0, max(x1 - g[3], g[1] - x2))
            if ov_y > 0.55 * min_h and gap_x <= tw * 0.025:
                g[0] = max(g[0], dens)
                g[1], g[2] = min(g[1], x1), min(g[2], y1)
                g[3], g[4] = max(g[3], x2), max(g[4], y2)
                da_gop = True
                break
        if not da_gop:
            gop.append([dens, x1, y1, x2, y2])
    # Uu tien toi da 8 o co mat do net chu cao nhat, sau do sap xep tu tren xuong duoi
    gop = sorted(gop, key=lambda g: g[0], reverse=True)[:8]
    gop.sort(key=lambda g: (g[2], g[1]))
    return [[round(g[1] / tw, 4), round(g[2] / th, 4), round(g[3] / tw, 4), round(g[4] / th, 4)] for g in gop]


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


def _ve_anh_mau(khung_ds, video_path, ra_jpg):
    """Ve 1 anh tong hop cac khung dai dien kem luoi toa do % va o ung vien danh so."""
    import cv2, numpy as np
    cap = cv2.VideoCapture(str(video_path))
    tiles = []
    for kf in khung_ds:
        cap.set(cv2.CAP_PROP_POS_MSEC, kf["t"] * 1000.0)
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        # Scale moi o ve chieu cao ~720px de Agent doc ro chu Trung ma file van gon
        scale = min(1.0, 720.0 / max(h, 1))
        if scale < 1.0:
            fr = cv2.resize(fr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        th, tw = fr.shape[:2]
        # Ve luoi 10% nhe
        luoi = fr.copy()
        for p in range(1, 10):
            gx, gy = int(tw * p / 10), int(th * p / 10)
            cv2.line(luoi, (gx, 0), (gx, th), (200, 200, 200), 1)
            cv2.line(luoi, (0, gy), (tw, gy), (200, 200, 200), 1)
        fr = cv2.addWeighted(fr, 0.80, luoi, 0.20, 0)
        for p in range(1, 10):
            gx, gy = int(tw * p / 10), int(th * p / 10)
            cv2.putText(fr, f".{p}", (gx + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2)
            cv2.putText(fr, f".{p}", (gx + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
            cv2.putText(fr, f".{p}", (3, gy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2)
            cv2.putText(fr, f".{p}", (3, gy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
        # Ve o ung vien danh so
        for o in kf["o"]:
            x1, y1, x2, y2 = [int(o["box"][0] * tw), int(o["box"][1] * th), int(o["box"][2] * tw), int(o["box"][3] * th)]
            cv2.rectangle(fr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            lbl = f"#{o['id']}"
            ly = max(18, y1 - 4)
            cv2.putText(fr, lbl, (x1, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(fr, lbl, (x1, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        # Thanh tieu de phia tren khung
        bar = np.zeros((34, tw, 3), dtype=np.uint8)
        txt = f"t={kf['t']:.1f}s ({kf['tu']:.1f}-{kf['den']:.1f}s)"
        fs_bar = min(0.62, max(0.42, tw / 550.0))
        cv2.putText(bar, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, fs_bar, (255, 255, 255), 2)
        tiles.append(np.vstack([bar, fr]))
    cap.release()
    if not tiles:
        return False
    # Xep luoi ngang (toi da 3 cot)
    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    th0, tw0 = tiles[0].shape[:2]
    pad_tile = np.zeros((th0, tw0, 3), dtype=np.uint8)
    grid_rows = []
    for r in range(rows):
        hang = []
        for c in range(cols):
            idx = r * cols + c
            t_img = tiles[idx] if idx < len(tiles) else pad_tile
            if t_img.shape[:2] != (th0, tw0):
                t_img = cv2.resize(t_img, (tw0, th0))
            hang.append(t_img)
        grid_rows.append(np.hstack(hang))
    cv2.imwrite(str(ra_jpg), np.vstack(grid_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return True


def quet_nhan_tinh(ten):
    """Quet video bang temporal median de tim cac khung chua chu tinh (loai bo chu chay danmaku).
    Luu noi bo vao _nhan/ung_vien.json va _nhan/khung_mau.jpg cho Agent xem o buoc 4."""
    import cv2, numpy as np
    d = thu_muc(ten)
    nh = d / "_nhan"
    nh.mkdir(exist_ok=True)
    f_uv, f_jpg = nh / "ung_vien.json", nh / "khung_mau.jpg"
    if f_uv.exists() and f_jpg.exists() and not LAM_LAI:
        return f_uv
    video = d / "video_clean.mp4"
    w, h = kich_thuoc(video)
    dai = do_dai(video)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dt = 0.5 if dai <= 180 else min(1.0, dai / 300.0)
    step = max(1, int(round(fps * dt)))
    tw = min(360, w)
    th = max(64, int(round(h * tw / max(w, 1))))
    vc = _vung_cam_sub(d, h)
    vc_th = (int(vc[0] * th / h), int(vc[1] * th / h)) if vc else None
    mau_fr, mau_t = [], []
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok2, fr = cap.retrieve()
            if ok2:
                mau_fr.append(cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA))
                mau_t.append(idx / fps)
        idx += 1
    cap.release()
    if not mau_fr:
        return None
    # Tinh cua so on dinh theo thoi gian (~1.5s -> loai hoan toan chu chay/danmaku)
    W = min(len(mau_fr), max(2, int(round(1.5 / dt)) + 1))
    win_ds = []
    ker3 = np.ones((3, 3), np.uint8)
    for i in range(0, len(mau_fr) - W + 1):
        stack = np.stack(mau_fr[i:i + W], axis=0)
        # Bo cua so vat ngang qua diem chuyen canh (khung dau khac han khung cuoi)
        doi_canh = float(np.mean(np.abs(stack[-1].astype(np.float32) - stack[0].astype(np.float32)))) > 24.0
        med = np.median(stack, axis=0).astype(np.uint8)
        ptp = (stack.max(axis=0).astype(np.int16) - stack.min(axis=0).astype(np.int16)).max(axis=2)
        on_dinh = cv2.dilate((ptp < 30).astype(np.uint8) * 255, ker3, iterations=1)
        med_g = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
        boxes = [] if doi_canh else _loc_o_ung_vien(med_g, on_dinh, vc_th)
        win_ds.append({
            "tu": mau_t[i],
            "den": mau_t[i + W - 1],
            "t": mau_t[i + W // 2],
            "boxes": boxes,
            "doi_canh": doi_canh,
            "thumb": cv2.resize(med_g, (32, 32)),
        })
    # Loai cua so chuyen canh neu van con cua so on dinh khac
    win_loc = [wd for wd in win_ds if not wd["doi_canh"]] or win_ds
    # Gom cac cua so lien ke co tap o tinh tuong tu thanh tung phan doan
    segs = []
    for wd in win_loc:
        if not segs:
            segs.append({"tu": wd["tu"], "den": wd["den"], "wds": [wd]})
            continue
        truoc = segs[-1]["wds"][-1]
        canh_doi = float(np.mean(np.abs(wd["thumb"].astype(np.float32) - truoc["thumb"].astype(np.float32)))) > 22.0
        # Kiem xem co o tinh moi xuat hien/bien mat khong
        b1, b2 = truoc["boxes"], wd["boxes"]
        if not b1 and not b2:
            o_giong = True
        elif not b1 or not b2:
            o_giong = False
        else:
            m1 = sum(1 for x in b1 if any(_iou(x, y) > 0.35 for y in b2)) / len(b1)
            m2 = sum(1 for y in b2 if any(_iou(x, y) > 0.35 for x in b1)) / len(b2)
            o_giong = min(m1, m2) >= 0.65
        if canh_doi or not o_giong:
            segs.append({"tu": wd["tu"], "den": wd["den"], "wds": [wd]})
        else:
            segs[-1]["den"] = wd["den"]
            segs[-1]["wds"].append(wd)
    # Chon toi da 6 khung dai dien bao phu cac phan doan khac nhau (uu tien doan co o tinh & dai)
    chon = []
    for s in segs:
        # Bo doan qua ngan (< 0.8s) neu co nhieu doan
        if len(segs) > 1 and (s["den"] - s["tu"]) < 0.8 and not any(x["boxes"] for x in s["wds"]):
            continue
        giua = s["wds"][len(s["wds"]) // 2]
        # Chon cua so co so o tinh nhieu nhat gan giua doan
        tot = max(s["wds"], key=lambda x: (len(x["boxes"]), -abs(x["t"] - giua["t"])))
        chon.append({"t": round(tot["t"], 2), "tu": round(s["tu"], 2), "den": round(s["den"], 2), "boxes": tot["boxes"]})
    if not chon:
        mid = win_ds[len(win_ds) // 2]
        chon = [{"t": round(mid["t"], 2), "tu": 0.0, "den": round(dai, 2), "boxes": mid["boxes"]}]
    # Neu nhieu hon 6 doan, uu tien giu doan co o tinh moi va trai deu theo thoi gian
    if len(chon) > 6:
        co_o = [c for c in chon if c["boxes"]]
        nguon_loc = co_o if len(co_o) >= 6 else chon
        buoc = np.linspace(0, len(nguon_loc) - 1, 6, dtype=int)
        chon = [nguon_loc[i] for i in sorted(set(buoc))]
    # Danh so ung vien duy nhat tren toan anh mau
    khung_ra, nid = [], 1
    for c in chon:
        o_ds = []
        for b in c["boxes"]:
            o_ds.append({"id": nid, "box": b})
            nid += 1
        khung_ra.append({"t": c["t"], "tu": c["tu"], "den": c["den"], "o": o_ds})
    _ve_anh_mau(khung_ra, video, f_jpg)
    f_uv.write_text(json.dumps({"w": w, "h": h, "dai": round(dai, 3), "khung": khung_ra}, ensure_ascii=False, indent=2), encoding="utf-8")
    ghi_log(d, f"quet-nhan: {len(khung_ra)} khung mau, {nid - 1} o tinh ung vien -> _nhan/khung_mau.jpg")
    return f_uv


def kiem_nhan(ten):
    """Kiem file noi bo _nhan/nhan_tinh.json do Agent ghi o buoc 4."""
    d = thu_muc(ten)
    nh = d / "_nhan"
    f_uv, f_nt = nh / "ung_vien.json", nh / "nhan_tinh.json"
    if not CAU_HINH.get("dich_nhan_tinh", True) or not f_uv.exists():
        return []
    if not f_nt.exists():
        return ["chua co _nhan/nhan_tinh.json (xem _nhan/khung_mau.jpg; ghi [] neu khong co nhan tinh)"]
    try:
        ds = json.loads(f_nt.read_text(encoding="utf-8-sig"))
    except Exception as e:
        return [f"_nhan/nhan_tinh.json sai cu phap JSON: {e}"]
    if not isinstance(ds, list):
        return ["_nhan/nhan_tinh.json phai la mang JSON ([...] hoac [])"]
    uv = json.loads(f_uv.read_text(encoding="utf-8"))
    id_map = {o["id"]: (kf["t"], o["box"]) for kf in uv.get("khung", []) for o in kf.get("o", [])}
    loi = []
    for i, item in enumerate(ds, 1):
        if not isinstance(item, dict):
            loi.append(f"nhan {i} khong phai object")
            continue
        if not str(item.get("vi", "")).strip():
            loi.append(f"nhan {i} thieu chu tieng Viet ('vi')")
        if "ung_vien" in item and item["ung_vien"] is not None:
            if item["ung_vien"] not in id_map:
                loi.append(f"nhan {i}: ung_vien #{item['ung_vien']} khong co trong _nhan/ung_vien.json")
        else:
            b = item.get("box")
            if not (isinstance(b, list) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b)
                    and 0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
                loi.append(f"nhan {i} thieu 'ung_vien' hoac 'box': [x1, y1, x2, y2] trong [0..1]")
    return loi


def _giai_nhan_va_theo_doi(d, video, w, h, dai):
    """Chuyen _nhan/nhan_tinh.json thanh toa do pixel om sat + khoang thoi gian [start, end] chinh xac."""
    import cv2, numpy as np
    nh = d / "_nhan"
    f_uv, f_nt = nh / "ung_vien.json", nh / "nhan_tinh.json"
    if not CAU_HINH.get("dich_nhan_tinh", True) or not f_nt.exists():
        return []
    ds = json.loads(f_nt.read_text(encoding="utf-8-sig"))
    if not ds:
        return []
    uv = json.loads(f_uv.read_text(encoding="utf-8")) if f_uv.exists() else {"khung": []}
    id_map = {o["id"]: (kf["t"], o["box"]) for kf in uv.get("khung", []) for o in kf.get("o", [])}
    mac_dinh_t = uv["khung"][0]["t"] if uv.get("khung") else dai / 2.0
    pad_x = max(8, int(w * 0.016))
    pad_y = max(6, int(h * 0.010))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    def doc_tai(t_sec):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, min(dai - 0.05, t_sec)) * 1000.0)
        ok, fr = cap.read()
        return fr if ok else None

    muc = []
    for item in ds:
        vi = str(item["vi"]).strip()
        if item.get("ung_vien") in id_map:
            ref_t, box = id_map[item["ung_vien"]]
            tu_uv = True
        else:
            box = item["box"]
            ref_t = float(item.get("t", mac_dinh_t))
            tu_uv = False
        x1 = max(0, int(round(box[0] * w)))
        y1 = max(0, int(round(box[1] * h)))
        x2 = min(w, int(round(box[2] * w)))
        y2 = min(h, int(round(box[3] * h)))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        # Lay 3 khung quanh ref_t de tinh anh trung vi + mat na net chu on dinh
        f3 = [fr for dt_off in (-0.3, 0.0, 0.3) if (fr := doc_tai(ref_t + dt_off)) is not None]
        if not f3:
            continue
        crops = np.stack([fr[y1:y2, x1:x2] for fr in f3], axis=0)
        ref_med = np.median(crops, axis=0).astype(np.uint8)
        # Neu box do Agent tu uoc luong, om sat lai theo canh tinh trong vung do (neu ro net)
        if not tu_uv and crops.shape[1] >= 12 and crops.shape[2] >= 12:
            ptp = (crops.max(axis=0).astype(np.int16) - crops.min(axis=0).astype(np.int16)).max(axis=2)
            eg = cv2.Canny(cv2.cvtColor(ref_med, cv2.COLOR_BGR2GRAY), 70, 160)
            st = cv2.bitwise_and(eg, (ptp < 32).astype(np.uint8) * 255)
            ys, xs = np.where(st > 0)
            if len(xs) > 25:
                nx1, ny1, nx2, ny2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                if (nx2 - nx1) >= 0.35 * (x2 - x1) and (ny2 - ny1) >= 0.30 * (y2 - y1):
                    x1, y1, x2, y2 = x1 + nx1, y1 + ny1, x1 + nx2, y1 + ny2
                    crops = np.stack([fr[y1:y2, x1:x2] for fr in f3], axis=0)
                    ref_med = np.median(crops, axis=0).astype(np.uint8)
        # Noi padding che kin vien chu, lam chan kich thuoc cho yuv420p
        px1 = max(0, (x1 - pad_x) & ~1)
        py1 = max(0, (y1 - pad_y) & ~1)
        px2 = min(w & ~1, ((x2 + pad_x + 1) & ~1))
        py2 = min(h & ~1, ((y2 + pad_y + 1) & ~1))
        if px2 - px1 < 8 or py2 - py1 < 8:
            continue
        # Tinh ref_med va mask net chu tren dung o co padding
        c_pad = np.stack([fr[py1:py2, px1:px2] for fr in f3], axis=0)
        med_pad = np.median(c_pad, axis=0).astype(np.uint8)
        med_g = cv2.cvtColor(med_pad, cv2.COLOR_BGR2GRAY)
        eg = cv2.Canny(med_g, 70, 160)
        mask = cv2.dilate(eg, np.ones((5, 5), np.uint8), iterations=1) > 0
        if mask.sum() < 0.05 * mask.size:
            mask = np.ones_like(med_g, dtype=bool)
        tu_tay = item.get("tu")
        den_tay = item.get("den")
        muc.append({
            "vi": vi, "box": (px1, py1, px2, py2), "ref_t": ref_t,
            "ref_med": med_pad, "ref_g": med_g.astype(np.float32), "mask": mask,
            "manual": (float(tu_tay), float(den_tay)) if tu_tay is not None and den_tay is not None else None,
            "hits": [],
        })
    if not muc:
        cap.release()
        return []
    # Quet tuan tu 1 luot toan video (~5 fps) de bam chinh xac moc hien/an cua moi nhan
    ts_list = []
    can_quet = [m for m in muc if m["manual"] is None]
    if can_quet:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        step = max(1, int(round(fps / 5.0)))
        idx = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok2, fr = cap.retrieve()
                if ok2:
                    t_cur = idx / fps
                    ts_list.append(t_cur)
                    for m in can_quet:
                        x1, y1, x2, y2 = m["box"]
                        cur = fr[y1:y2, x1:x2]
                        mk = m["mask"]
                        mad = float(np.mean(np.abs(cur[mk].astype(np.float32) - m["ref_med"][mk].astype(np.float32))))
                        cg = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float32)[mk]
                        rg = m["ref_g"][mk]
                        cs, rs = cg.std(), rg.std()
                        ncc = float(np.mean((cg - cg.mean()) * (rg - rg.mean())) / (cs * rs)) if cs > 2.0 and rs > 2.0 else 0.0
                        co = (mad < 28.0 and ncc > 0.55) or (mad < 18.0) or (ncc > 0.78 and mad < 45.0)
                        m["hits"].append(co)
            idx += 1
    cap.release()
    # Chuyen chuoi True/False thanh cac khoang [start, end] muot ma
    ket_qua = []
    for m in muc:
        if m["manual"] is not None:
            khoang = [m["manual"]]
        else:
            h_arr = list(m["hits"])
            # Lap khe dut ngan (<= 2 mau ~ 0.4s)
            for k in range(1, len(h_arr) - 1):
                if not h_arr[k] and h_arr[k - 1] and h_arr[k + 1]:
                    h_arr[k] = True
            for k in range(1, len(h_arr) - 2):
                if not h_arr[k] and not h_arr[k + 1] and h_arr[k - 1] and h_arr[k + 2]:
                    h_arr[k] = h_arr[k + 1] = True
            khoang, st_i = [], None
            for k, v in enumerate(h_arr):
                if v and st_i is None:
                    st_i = k
                elif not v and st_i is not None:
                    s_t = max(0.0, ts_list[st_i] - 0.1)
                    e_t = min(dai, ts_list[k - 1] + 0.15)
                    if e_t - s_t >= 0.5 or (s_t <= m["ref_t"] <= e_t):
                        khoang.append((round(s_t, 2), round(e_t, 2)))
                    st_i = None
            if st_i is not None:
                s_t = max(0.0, ts_list[st_i] - 0.1)
                e_t = round(dai, 2)
                if e_t - s_t >= 0.5 or (s_t <= m["ref_t"] <= e_t):
                    khoang.append((round(s_t, 2), e_t))
            if not khoang:
                khoang = [(0.0, round(dai, 2))]
        ket_qua.append({"vi": m["vi"], "box": m["box"], "khoang": khoang})
    return ket_qua


def _ass_tg(x):
    cs = int(round(max(0.0, float(x)) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _viet_ass_nhan(nhan_ds, w, h, f_ass):
    """Tao file ASS cho cac nhan tinh voi phong cach giong het sub loi thoai chinh."""
    co_chinh = 11 if h > w else 16
    co_px = max(20, int(round(co_chinh * (h / 288.0))))
    vien_px = round(max(2.0, min(6.0, 1.5 * (h / 288.0))), 1)
    dong = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Nhan,Arial,{co_px},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
        f"-1,0,0,0,100,100,0,0,1,{vien_px},0,5,10,10,10,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for n in nhan_ds:
        x1, y1, x2, y2 = n["box"]
        bw, bh = x2 - x1, y2 - y1
        cx, cy = int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))
        vi = n["vi"].replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        # Can co chu vua chieu cao o nhan, thu nho nhe neu chu Viet dai hon khung nhieu
        fs = int(round(max(co_px * 0.65, min(co_px * 1.10, bh * 0.78))))
        uoc_rong = max(1, len(n["vi"])) * 0.54 * fs
        if uoc_rong > bw * 1.35:
            fs = max(18, int(round(fs * (bw * 1.35) / uoc_rong)))
        for s, e in n["khoang"]:
            dong.append(f"Dialogue: 0,{_ass_tg(s)},{_ass_tg(e)},Nhan,,0,0,0,,{{\\an5\\pos({cx},{cy})\\fs{fs}}}{vi}")
    f_ass.write_text("\n".join(dong) + "\n", encoding="utf-8")


def transcribe(ten):
    """3. faster-whisper nghe tieng Trung -> srt/transcript_zh.srt (tu dung CUDA GPU neu co)."""
    d = thu_muc(ten)
    ra = d / "srt" / "transcript_zh.srt"
    if da_co(ra):
        return ra
    from faster_whisper import WhisperModel
    import soundfile as sf
    t0 = time.time()
    # Thu that 01/12/2026: faster-whisper 1.2.1 doc file qua thu vien av, ban av cai kem vieneu bao loi
    # "open() got an unexpected keyword argument 'metadata_errors'". Tach am thanh bang ffmpeg roi dua mang so vao.
    wav = d / "_am_thanh_16k.wav"
    chay(["ffmpeg", "-y", "-i", str(d / "video_clean.mp4"), "-vn", "-ac", "1", "-ar", "16000", str(wav)])
    am, _ = sf.read(wav, dtype="float32")

    che_do = _che_do_thiet_bi()
    ds, dev_dung, ct_dung = None, "cpu", "int8"
    if che_do != "cpu":
        _them_duong_dan_cuda_dll()
        co_cuda = False
        try:
            import ctranslate2
            co_cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            co_cuda = False
        if co_cuda:
            loi_cuoi = None
            for ct in ("float16", "int8_float16", "float32"):
                try:
                    m = WhisperModel(CAU_HINH["whisper_model"], device="cuda", compute_type=ct)
                    seg, info = m.transcribe(am, language="zh", vad_filter=True)
                    ds = [[s.start, s.end, s.text.strip()] for s in seg if s.text.strip()]
                    dev_dung, ct_dung = "cuda", ct
                    del m
                    gc.collect()
                    break
                except Exception as e:
                    loi_cuoi = e
                    continue
            if ds is None and loi_cuoi is not None:
                ghi_log(d, f"  CANH BAO transcribe GPU loi ({loi_cuoi}), tu chuyen sang CPU int8")
    if ds is None:
        m = WhisperModel(CAU_HINH["whisper_model"], device="cpu", compute_type="int8")
        seg, info = m.transcribe(am, language="zh", vad_filter=True)
        ds = [[s.start, s.end, s.text.strip()] for s in seg if s.text.strip()]
        dev_dung, ct_dung = "cpu", "int8"

    ghi_srt(ds, ra)
    ghi_log(d, f"transcribe: {len(ds)} cau, model {CAU_HINH['whisper_model']} ({dev_dung}/{ct_dung}), {time.time() - t0:.1f} giay")
    return ra


def kiem_dich(ten):
    """Kiem sub_viet.srt: timing tang dan, khong trong, <= max_tu tu/cau, phu het cac doan tieng Trung, giu so."""
    d = thu_muc(ten)
    f_vi, f_zh = d / "srt" / "sub_viet.srt", d / "srt" / "transcript_zh.srt"
    if not f_vi.exists():
        return [f"chua co {f_vi.name}"]
    vi, zh, loi = doc_srt(f_vi), doc_srt(f_zh), []
    dai = do_dai(d / "video_clean.mp4")
    for i, (a, b, t) in enumerate(vi, 1):
        if not t:
            loi.append(f"cau {i} trong")
        if b <= a or b > dai + 0.5:
            loi.append(f"cau {i} timing sai ({tg(a)} -> {tg(b)})")
        if i > 1 and a < vi[i - 2][0]:
            loi.append(f"cau {i} bat dau truoc cau {i - 1}")
        if len(t.split()) > CAU_HINH["max_tu"]:
            loi.append(f"cau {i} co {len(t.split())} tu (toi da {CAU_HINH['max_tu']})")
    for j, (a, b, t) in enumerate(zh, 1):
        if not any(x < b and y > a for x, y, _ in vi):
            loi.append(f"doan tieng Trung {j} ({tg(a)}) khong co sub Viet nao")
        so = re.findall(r"\d+(?:[.,]\d+)?", t)
        gan = " ".join(x[2] for x in vi if x[0] < b and x[1] > a)
        for s in so:
            if s not in gan.replace(".", "").replace(",", "") and s not in gan:
                loi.append(f"so {s} o doan {j} khong thay trong sub Viet")
    return loi


def translate(ten):
    """4. Buoc nay do AI agent lam theo quy tac dich trong SKILL.md: doc transcript_zh.srt, viet srt/sub_viet.srt,
    va (neu bat dich_nhan_tinh) xem _nhan/khung_mau.jpg de ghi _nhan/nhan_tinh.json.
    Ham chi kiem file agent viet ra; chua co hoac sai quy tac thi dung lai (ma thoat 3)."""
    d = thu_muc(ten)
    if CAU_HINH.get("dich_nhan_tinh", True):
        quet_nhan_tinh(ten)
    loi = kiem_dich(ten)
    loi_nhan = kiem_nhan(ten)
    if loi or loi_nhan:
        tat_ca = loi + loi_nhan
        ghi_log(d, "translate: CHO DICH / CAN SUA:\n  - " + "\n  - ".join(tat_ca[:30]))
        if loi:
            print(f"\n>> Agent: dich {d / 'srt' / 'transcript_zh.srt'} theo quy tac trong SKILL.md, luu thanh {d / 'srt' / 'sub_viet.srt'}.")
        if loi_nhan:
            print(f">> Agent: xem {d / '_nhan' / 'khung_mau.jpg'} (va {d / '_nhan' / 'ung_vien.json'}) de dich cac nhan tinh tieng Trung (bo qua chu chay danmaku & do vat nen), luu thanh {d / '_nhan' / 'nhan_tinh.json'} (hoac [] neu khong co).")
        print(">> Xong thi chay kiem-dich roi chay lai lenh cu.")
        sys.exit(3)
    so_nhan = 0
    f_nt = d / "_nhan" / "nhan_tinh.json"
    if CAU_HINH.get("dich_nhan_tinh", True) and f_nt.exists():
        so_nhan = len(json.loads(f_nt.read_text(encoding="utf-8-sig")))
    ghi_log(d, f"translate: sub_viet.srt dat ({len(doc_srt(d / 'srt' / 'sub_viet.srt'))} cau), nhan tinh: {so_nhan}")
    return d / "srt" / "sub_viet.srt"


def burn(ten):
    """5. Burn sub Viet (va che + gan chu Viet cho cac nhan tinh neu co): chu trang, vien den, dam."""
    d = thu_muc(ten)
    ra = d / "video_sub.mp4"
    if da_co(ra):
        return ra
    video = d / "video_clean.mp4"
    w, h = kich_thuoc(video)
    dai = do_dai(video)
    # Co chu va le tinh theo khung 288 dong cua libass (khong phu thuoc do phan giai). Thu that 01/12/2026:
    # co 16 ra 3 dong tren video doc 720x1280 -> doc 11 (video doc) / 16 (video ngang) cho 1-2 dong.
    co = 11 if h > w else 16
    le = 17                                            # khoang 6% chieu cao tinh tu mep duoi
    f_vung = d / "vung_sub.json"
    if f_vung.exists():                                # dat sub Viet de len vung sub Trung da lam mo
        v = json.loads(f_vung.read_text(encoding="utf-8"))
        le = max(8, round((v["h"] - v["y2"]) / v["h"] * 288))
    style = (f"FontName=Arial,FontSize={co},PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,"
             f"Outline=1.5,Shadow=0,Bold=1,Alignment=2,MarginV={le},WrapStyle=0")
    nhan_ds = _giai_nhan_va_theo_doi(d, video, w, h, dai)
    if nhan_ds:
        f_ass = d / "_nhan" / "nhan_tinh.ass"
        _viet_ass_nhan(nhan_ds, w, h, f_ass)
        k = len(nhan_ds)
        outs = "".join(f"[c{i}]" for i in range(k))
        parts = [f"[0:v]split={k + 1}[v0]{outs}"]
        for i, n in enumerate(nhan_ds):
            x1, y1, x2, y2 = n["box"]
            bw, bh = x2 - x1, y2 - y1
            sig = round(max(6.0, min(14.0, min(bw, bh) * 0.22)), 1)
            parts.append(f"[c{i}]crop={bw}:{bh}:{x1}:{y1},gblur=sigma={sig}:steps=2[m{i}]")
        cur = "[v0]"
        for i, n in enumerate(nhan_ds):
            x1, y1, _, _ = n["box"]
            en = "+".join(f"between(t,{s:.2f},{e:.2f})" for s, e in n["khoang"])
            nxt = f"[v{i + 1}]"
            parts.append(f"{cur}[m{i}]overlay={x1}:{y1}:enable='{en}'{nxt}")
            cur = nxt
        parts.append(f"{cur}ass=_nhan/nhan_tinh.ass,subtitles=srt/sub_viet.srt:force_style='{style}',format=yuv420p[vout]")
        enc = _chay_ffmpeg_video(
            ["ffmpeg", "-y", "-i", "video_clean.mp4", "-filter_complex", ";".join(parts), "-map", "[vout]", "-map", "0:a?"],
            ["-c:a", "copy", "video_sub.mp4"],
            cwd=d,
        )
        mo_ta = ", ".join(f"'{n['vi']}' ({'+'.join(f'{s:.1f}-{e:.1f}s' for s, e in n['khoang'])})" for n in nhan_ds)
        ghi_log(d, f"burn: xong video_sub.mp4 (co chu {co}, le duoi {le}/288, khung {w}x{h}, {enc}, {len(nhan_ds)} nhan tinh: {mo_ta})")
    else:
        # chay trong thu muc video de duong dan srt khong co o dia (tranh loi dau ':' cua bo loc subtitles tren Windows)
        enc = _chay_ffmpeg_video(
            ["ffmpeg", "-y", "-i", "video_clean.mp4", "-vf", f"subtitles=srt/sub_viet.srt:force_style='{style}',format=yuv420p"],
            ["-c:a", "copy", "video_sub.mp4"],
            cwd=d,
        )
        ghi_log(d, f"burn: xong video_sub.mp4 (co chu {co}, le duoi {le}/288, khung {w}x{h}, {enc})")
    return ra


def chon_giong(tts):
    # VieNeu 3.8.6 tra ve danh sach (nhan, ten), vd ("⭐ Trúc Ly — Nữ · Bắc · Phong cách tự nhiên", "Trúc Ly")
    ten = CAU_HINH["giong"]
    if ten:
        return ten
    for v in tts.list_preset_voices():
        nhan = (v[0] if isinstance(v, (list, tuple)) else str(v)).lower()
        if "nữ · bắc" in nhan:
            return v[1] if isinstance(v, (list, tuple)) else v
    sys.exit("Khong tu tim duoc giong nu Bac. Chay: python -c \"from vieneu import Vieneu; print(Vieneu(mode='v3turbo').list_preset_voices())\" roi ghi ten giong vao cau_hinh.json, muc 'giong'")


def _tai_vieneu(d):
    """Tai VieNeu v3 Turbo: tu dung PyTorch CUDA khi co GPU + torch CUDA + transformers, tu lui ve ONNX CPU."""
    from vieneu import Vieneu
    if _che_do_thiet_bi() != "cpu":
        co_torch_cuda = False
        bs = 4
        try:
            import torch
            co_torch_cuda = torch.cuda.is_available()
            if co_torch_cuda:
                bs = _co_lo_tts()
        except Exception:
            co_torch_cuda = False
        if co_torch_cuda:
            try:
                return Vieneu(mode="v3turbo", device="cuda", backend="pytorch", max_batch_size=bs), f"cuda/pytorch(lo={bs})", bs
            except Exception as e:
                ghi_log(d, f"  CANH BAO tts GPU loi ({e}), tu chuyen sang CPU ONNX")
    return Vieneu(mode="v3turbo", device="cpu", backend="onnx"), "cpu/onnx", 1


def tts(ten):
    """6. VieNeu v3 Turbo doc tung cau sub_viet.srt, dat dung moc thoi gian -> voice_viet.wav dai bang video."""
    import numpy as np, soundfile as sf
    d = thu_muc(ten)
    ra = d / "voice_viet.wav"
    if da_co(ra):
        return ra
    t0 = time.time()
    tam = d / "_tts"
    tam.mkdir(exist_ok=True)
    cau = doc_srt(d / "srt" / "sub_viet.srt")
    dai = do_dai(d / "video_clean.mp4")

    # Neu da co ten giong co dinh va tat ca cac cau da cache san -> khoi can tai model VieNeu
    giong_cfg = CAU_HINH["giong"]
    da_cache_het = bool(giong_cfg) and all(
        (tam / f"cau_{i + 1:03d}.wav").exists()
        and (tam / f"cau_{i + 1:03d}.txt").exists()
        and (tam / f"cau_{i + 1:03d}.txt").read_text(encoding="utf-8") == f"{giong_cfg}|{t}"
        for i, (_, _, t) in enumerate(cau)
    )
    if da_cache_het:
        giong, thiet_bi_tts, so_moi = giong_cfg, "cache", 0
    else:
        m, thiet_bi_tts, bs = _tai_vieneu(d)
        try:
            giong = chon_giong(m)
            can_doc = []
            for i, (_, _, t) in enumerate(cau):
                f, f_chu = tam / f"cau_{i + 1:03d}.wav", tam / f"cau_{i + 1:03d}.txt"
                dau = f"{giong}|{t}"                                   # chi doc lai cau nao doi chu hoac doi giong
                if not f.exists() or not f_chu.exists() or f_chu.read_text(encoding="utf-8") != dau:
                    can_doc.append((i, t, f, f_chu, dau))
            so_moi = len(can_doc)
            if can_doc:
                if getattr(m, "backend", "") == "pytorch" and hasattr(m, "infer_batch") and len(can_doc) > 1 and bs > 1:
                    for k in range(0, len(can_doc), bs):
                        nhom = can_doc[k:k + bs]
                        try:
                            wavs = m.infer_batch([x[1] for x in nhom], voice=giong, batch_size=bs)
                            for (_, _, f, f_chu, dau), wav_out in zip(nhom, wavs):
                                m.save(wav_out, str(f))
                                f_chu.write_text(dau, encoding="utf-8")
                        except Exception as e:
                            ghi_log(d, f"  CANH BAO tts batch GPU loi ({e}), doc tung cau")
                            try:
                                import torch
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                            for _, t_i, f, f_chu, dau in nhom:
                                m.save(m.infer(t_i, voice=giong), str(f))
                                f_chu.write_text(dau, encoding="utf-8")
                else:
                    for _, t_i, f, f_chu, dau in can_doc:
                        m.save(m.infer(t_i, voice=giong), str(f))
                        f_chu.write_text(dau, encoding="utf-8")
        finally:
            if hasattr(m, "close"):
                m.close()
            del m
            gc.collect()
            if thiet_bi_tts.startswith("cuda"):
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    sr, track, canh_bao = None, None, []
    for i, (a, b, t) in enumerate(cau):
        f = tam / f"cau_{i + 1:03d}.wav"
        x, r = sf.read(f, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr is None:
            sr, track = r, np.zeros(int((dai + 1) * r), dtype="float32")
        toc = float(CAU_HINH["toc_do"])
        khung = (cau[i + 1][0] if i + 1 < len(cau) else dai) - a      # duoc doc tran sang khoang lang toi cau sau
        if len(x) / sr / toc > khung > 0:
            can = min(1.5, len(x) / sr / khung)
            canh_bao.append(f"cau {i + 1} dai {len(x) / sr:.1f}s, khung {khung:.1f}s -> tang toc {can:.2f}")
            toc = max(toc, can)
        if abs(toc - 1.0) > 0.01:
            f2 = tam / f"cau_{i + 1:03d}_x{toc:.2f}.wav"
            chay(["ffmpeg", "-y", "-i", str(f), "-filter:a", f"atempo={toc:.3f}", str(f2)])
            x, _ = sf.read(f2, dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
        s = int(a * sr)
        e = min(len(track), s + len(x))
        track[s:e] += x[:e - s]
    track = np.clip(track[:int(dai * sr)], -1, 1)
    sf.write(ra, track, sr)
    ghi_log(d, f"tts: {len(cau)} cau ({so_moi} moi), giong '{giong}', {thiet_bi_tts}, toc do {CAU_HINH['toc_do']}, {time.time() - t0:.1f} giay"
            + ("".join("\n  CANH BAO " + c for c in canh_bao) if canh_bao else ""))
    return ra


def mux(ten):
    """7. Ghep voice_viet.wav vao video_sub.mp4, tat tieng goc -> final/video_final.mp4"""
    d = thu_muc(ten)
    ra = d / "final" / "video_final.mp4"
    if da_co(ra):
        return ra
    chay(["ffmpeg", "-y", "-i", str(d / "video_sub.mp4"), "-i", str(d / "voice_viet.wav"), "-map", "0:v", "-map", "1:a",
          "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(ra)])
    ghi_log(d, f"mux: xong {ra.relative_to(GOC)} ({do_dai(ra):.1f} giay)")
    return ra


# ---------- dieu phoi ----------
def toi_buoc5(nguon, ten):
    download(nguon, ten)
    clean(ten)
    transcribe(ten)
    translate(ten)
    burn(ten)


def main():
    global LAM_LAI
    p = argparse.ArgumentParser()
    p.add_argument("lenh")
    p.add_argument("a", nargs="?")
    p.add_argument("b", nargs="?")
    p.add_argument("--mode", default="duyet", choices=["duyet", "full"])
    p.add_argument("--ten")
    p.add_argument("--toc-do", type=float)
    p.add_argument("--thiet-bi", choices=["auto", "gpu", "cuda", "cpu"])
    p.add_argument("--lam-lai", action="store_true")
    g = p.parse_args()
    LAM_LAI = g.lam_lai
    if g.toc_do:
        CAU_HINH["toc_do"] = g.toc_do
    if g.thiet_bi:
        CAU_HINH["thiet_bi"] = g.thiet_bi
    if g.lenh == "run":
        ten = g.ten or ten_moi()
        toi_buoc5(g.a, ten)
        if g.mode == "full":
            tts(ten); mux(ten)
        else:
            print(f"\nDUNG DE DUYET: output/{ten}/video_sub.mp4 va output/{ten}/srt/sub_viet.srt. On thi chay: python pipeline.py tiep {ten}")
    elif g.lenh == "batch":
        links = [x.strip() for x in Path(g.a).read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
        for link in links:
            ten = ten_moi()
            print(f"\n=== {ten}: {link}")
            try:
                toi_buoc5(link, ten)
                if g.mode == "full":
                    tts(ten); mux(ten)
            except SystemExit as e:
                print(f"  {ten} dung o buoc dang lam ({e}). Lam tiep video sau.")
    elif g.lenh == "tiep":
        LAM_LAI = False
        tts(g.a); mux(g.a)
    elif g.lenh == "sua-sub":
        d = thu_muc(g.a)
        shutil.copy2(g.b, d / "srt" / "sub_viet.srt")
        loi = kiem_dich(g.a)
        if loi:
            sys.exit("Sub moi chua dat:\n  - " + "\n  - ".join(loi))
        LAM_LAI = True
        burn(g.a); tts(g.a); mux(g.a)
    elif g.lenh == "sua-voice":
        LAM_LAI = True
        tts(g.a); mux(g.a)
    elif g.lenh == "lech":
        d, dt = thu_muc(g.a), float(g.b)
        f = d / "srt" / "sub_viet.srt"
        shutil.copy2(f, d / "srt" / f"sub_viet_truoc_lech_{time.strftime('%H%M%S')}.srt")
        ghi_srt([[max(0, a + dt), max(0.05, b + dt), t] for a, b, t in doc_srt(f)], f)
        ghi_log(d, f"lech: doi timing sub {dt:+.2f} giay")
        LAM_LAI = True
        burn(g.a); tts(g.a); mux(g.a)
    elif g.lenh == "kiem-dich":
        loi = kiem_dich(g.a) + kiem_nhan(g.a)
        print("DAT" if not loi else "CHUA DAT:\n  - " + "\n  - ".join(loi))
        sys.exit(0 if not loi else 3)
    elif g.lenh == "kiem-gpu":
        kiem_gpu()
    elif g.lenh == "buoc":
        ham = {"download": download, "clean": clean, "transcribe": transcribe, "quet-nhan": quet_nhan_tinh,
               "translate": translate, "burn": burn, "tts": tts, "mux": mux}[g.a]
        if g.a == "download":
            ham(g.b, g.ten or ten_moi())
        else:
            ham(g.b)
    else:
        sys.exit("Lenh khong dung. Xem danh sach lenh o dau file pipeline.py")


if __name__ == "__main__":
    main()
