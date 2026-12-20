"""Tiny additive bundle. Requires an existing archive16 test directory."""
import hashlib
import io
from pathlib import Path
import sys
import tarfile

here=Path(__file__).resolve().parent


def package(target):
    files=['margin_ti16.py','margin_ti16.sh']
    hashes=''.join(hashlib.sha256((here/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files)
    if hashes!=(here/'margin_ti16.sha256').read_text():
        raise ValueError('frozen source was modified')
    with tarfile.open(target,'w') as pack:
        for f in files+['margin_ti16.sha256']:
            data=(here/f).read_bytes()
            p=tarfile.TarInfo('archive16/'+f)
            p.mode=0o600
            p.size=len(data)
            pack.addfile(p,io.BytesIO(data))
    print(hashlib.sha256(Path(target).read_bytes()).hexdigest(),Path(target).stat().st_size)


if __name__=='__main__':
    package(sys.argv[1])
