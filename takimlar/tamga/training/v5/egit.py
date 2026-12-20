"""Colab eğitim yürütücüsü: Drive'daki son kayıttan sürdürür, yeni kayıtları Drive'a kopyalar, takılma/çökmede yeniden başlatır."""
import glob, os, re, shutil, subprocess, sys, threading, time
KOK = os.environ.get('KOK', '/content/t3_gemstone'); DRIVE = os.environ.get('DRIVE', '/content/drive/MyDrive/tamga_colab/calisma_v5')
W = f'{KOK}/egitim/calisma_v5'; P = f'{KOK}/.venv-gpu/bin/python'; LOG = f'{W}/egitim.log'; EK = sys.argv[1:]
os.makedirs(W, exist_ok=True); os.makedirs(DRIVE, exist_ok=True)
ortam = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}; ortam['MPLBACKEND'] = 'Agg'
kilit = threading.Lock()
def kopyala(a, b):
    shutil.copyfile(a, b + '.gecici'); os.replace(b + '.gecici', b)
def esitle(bekle=20):
    with kilit:
        for p in glob.glob(f'{W}/*.pth'):
            h = f'{DRIVE}/{os.path.basename(p)}'
            try:
                if time.time() - os.path.getmtime(p) >= bekle and not (os.path.exists(h) and os.path.getsize(h) == os.path.getsize(p)): kopyala(p, h)
            except FileNotFoundError: pass  # eski ara kayıt bu sırada silinmiş olabilir
        try:
            s = os.path.basename(open(f'{W}/last_checkpoint').read().strip())
            if os.path.exists(f'{DRIVE}/{s}'): open(f'{DRIVE}/son_kayit.txt', 'w').write(s)
        except FileNotFoundError: pass
        if os.path.exists(LOG): kopyala(LOG, f'{DRIVE}/egitim.log')
def surekli():
    while True:
        time.sleep(60)
        try: esitle()
        except OSError as e: print('!! Drive kopyası başarısız, yeniden denenecek:', e, flush=True)
if not os.path.exists(f'{W}/last_checkpoint') and os.path.exists(f'{DRIVE}/son_kayit.txt'):
    s = open(f'{DRIVE}/son_kayit.txt').read().strip()
    for p in {f'{DRIVE}/{s}', *glob.glob(f'{DRIVE}/best_*.pth'), f'{DRIVE}/egitim.log'}:
        if os.path.exists(p): shutil.copyfile(p, f'{W}/{os.path.basename(p)}')
    open(f'{W}/last_checkpoint', 'w').write(f'{W}/{s}'); print("Drive'daki kayıttan sürdürülecek:", s, flush=True)
threading.Thread(target=surekli, daemon=True).start()
def kos():
    devam = ['--resume'] if os.path.exists(f'{W}/last_checkpoint') else []
    isci = os.cpu_count() or 2
    kom = [P, '-W', 'ignore', 'tools/train.py', f'{KOK}/egitim/tamga_v5.py', *devam, '--cfg-options', f'train_dataloader.num_workers={isci}', 'val_dataloader.num_workers=2', *EK]
    print('Başlıyor', devam, 'işçi', isci, flush=True); son = [time.time()]
    with open(LOG, 'a') as g:
        s = subprocess.Popen(kom, cwd=f'{KOK}/edgeai-tensorlab/edgeai-mmdetection', env=ortam, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', start_new_session=True)
        def bekci():
            while s.poll() is None:
                time.sleep(20)
                if time.time() - son[0] > 900: print('Takıldı, yeniden başlatılıyor', flush=True); os.killpg(s.pid, 9); return
        threading.Thread(target=bekci, daemon=True).start(); n = 0
        for l in s.stdout:
            son[0] = time.time(); g.write(l); g.flush()
            if 'Epoch(train)' in l:
                n += 1
                if n % 4 == 1: print(re.sub(r'.*INFO - |base_lr: \S+\s*|data_time: \S+\s*|memory: \S+\s*|loss_\w+: \S+\s*', '', l).strip(), flush=True)
            elif re.search(r'bbox_mAP_50: |Error|best checkpoint|Resumed', l): print(re.sub(r'.*INFO - ', '', l).strip()[:300], flush=True)
        return s.wait()
for d in range(5):
    r = kos(); esitle(0)
    if r == 0: print('EGITIM_BITTI — kayıtlar:', DRIVE); sys.exit(0)
    print(f'Durdu (kod {r}), deneme {d + 1}/5', flush=True); time.sleep(10)
sys.exit('EGITIM_BASARISIZ: ayrıntı egitim.log içinde')
