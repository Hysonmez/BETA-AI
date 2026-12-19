"""Her turun kaydını iki biçimde (ema = state_dict, ham = ema_state_dict) ONNX'e aktarıp Drive'a kopyalar."""
import glob, os, re, shutil, subprocess, sys
import torch
KOK = os.environ.get('KOK', '/content/t3_gemstone'); D = os.environ.get('DRIVE', '/content/drive/MyDrive/tamga_colab/calisma_v5'); W = f'{KOK}/egitim/calisma_v5'
ortam = dict(os.environ, MPLBACKEND='Agg', CUDA_VISIBLE_DEVICES=''); ortam.pop('PYTHONPATH', None); os.makedirs(f'{D}/onnx', exist_ok=True); hata = 0
for p in sorted(glob.glob(f'{W}/epoch_*.pth')):
    t = re.search(r'epoch_(\d+)', p)[1]; c = torch.load(p, map_location='cpu', weights_only=False)
    for tur, sd in (('ema', c['state_dict']), ('ham', {k[7:]: v for k, v in c['ema_state_dict'].items() if k.startswith('module.')})):
        ad = f'v5n_epoch{t}_{tur}'; cik = f'{W}/onnx_{t}_{tur}'; os.makedirs(cik, exist_ok=True); torch.save({'state_dict': sd}, f'{cik}/a.pth')
        r = subprocess.run([sys.executable, '-W', 'ignore', f'{KOK}/egitim/onnx_aktar.py', f'{KOK}/egitim/tamga_v5.py', f'{cik}/a.pth', cik], cwd=f'{KOK}/edgeai-tensorlab/edgeai-mmdetection', env=ortam, capture_output=True, text=True)
        tamam = os.path.exists(f'{cik}/model.onnx') and 'ONNX tamam' in r.stdout
        if tamam: shutil.copyfile(f'{cik}/model.onnx', f'{D}/onnx/{ad}.onnx')
        else: hata += 1
        print(ad, next((l for l in r.stdout.split('\n') if l.startswith('eksik')), ''), 'TAMAM' if tamam else 'HATA ' + r.stderr[-400:], flush=True)
print('ONNX_BITTI' if not hata else f'{hata} aktarım başarısız; .pth kayıtları Drive\'da')
