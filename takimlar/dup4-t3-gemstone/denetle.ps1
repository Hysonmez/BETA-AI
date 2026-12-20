# Resmî olcum/kontrol.py değişmez.
# Windows System32 bash ve Git Bash, ters bölülü betik yolunu kaçış olarak yer.
# Denetleyici bu yüzden WSL içindeki Linux bash ile çalışır.
$ErrorActionPreference = "Stop"
$kok = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$surucu = $kok.Substring(0, 1).ToLower()
$kalan = $kok.Substring(2) -replace '\\', '/'
$wslKok = "/mnt/$surucu$kalan"
wsl -e bash -lc "python3 '$wslKok/olcum/kontrol.py' --takim dup4-t3-gemstone"
exit $LASTEXITCODE
