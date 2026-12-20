"""Time-separated follow-up. Never mix these into the unseen-voyage benchmark."""
import subprocess,concurrent.futures,hashlib
from pathlib import Path
parts={'20-16-07':6500000,'21-11-31':6500000,'28-14-13':6500000,'20-18-07':29000000,'21-14-08':29000000}
def get(pair):
    k,off=pair
    path=Path('run')/('later-'+k+'.raw')
    subprocess.run(['curl','-fsSL','--max-time','300','--retry','2','--range',f'{off}-{off+13999999}','--max-filesize','14000000',
        '-o',str(path),'https://canoe-data.s3.amazonaws.com/canoe-2025-08-'+k+'/imu/imu.csv'],check=True)
    print(k,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(2) as ex:list(ex.map(get,parts.items()))
