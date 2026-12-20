# Kart paketini repo disinda toplar. Agirlik ve .bin dosyalari repoya girmez; repoya yalniz SHA-256 listesi yazilir.
# Teslim agacindan (origin/main) calistirilir: runtime.py, v19_best.onnx ve juri test-seti oradan alinir.
# Kullanim: powershell -File paketle.ps1 [-Aktarim <o1-aktarim klasoru>]
param(
    [string]$Derleme = "$env:USERPROFILE\tidl-derleme-2026-12-20",
    [string]$Hedef = "$env:USERPROFILE\tidl-derleme-2026-12-20\paket-cozum\o1-tidl-cozum",
    [string]$Aktarim = ""
)
$ErrorActionPreference = "Stop"
$Bu = $PSScriptRoot
$Takim = (Resolve-Path "$Bu\..\..\..").Path
if (-not $Aktarim) { $Aktarim = "$Takim\o1-aktarim" }

if (Test-Path $Hedef) { Remove-Item -Recurse -Force $Hedef }
New-Item -ItemType Directory -Force "$Hedef\model", "$Hedef\aktarim\src\vision", "$Hedef\aktarim\olcum" | Out-Null

foreach ($f in "calistir.sh", "00_pasif_durum.sh", "tidl_tek.py", "v19_olc.py", "v19_karsilastir.py", "KART_PLANI.md") {
    Copy-Item "$Bu\$f" "$Hedef\$f"
}
Copy-Item "$Takim\src\vision\__init__.py", "$Takim\src\vision\runtime.py" "$Hedef\aktarim\src\vision\"
Copy-Item "$Aktarim\olcum\ortak.py" "$Hedef\aktarim\olcum\"
Copy-Item "$Takim\model\v19_best.onnx" "$Hedef\model\"
Copy-Item "$Derleme\model_tidl\v19_best_sekilli.onnx" "$Hedef\model\"
Copy-Item -Recurse "$Aktarim\test-seti" "$Hedef\test-seti"
Copy-Item -Recurse "$Takim\test-seti" "$Hedef\kutu-test-seti"
$adaylar = @{ "aday_a" = "artifacts_v19_8bit_t110000"; "aday_b" = "artifacts_v19_8bit_t110000_dikkatarm" }
foreach ($ad in $adaylar.Keys) {
    New-Item -ItemType Directory -Force "$Hedef\$ad" | Out-Null
    Get-ChildItem "$Derleme\cikti\$($adaylar[$ad])" -File | Copy-Item -Destination "$Hedef\$ad\"
}

foreach ($f in Get-ChildItem $Hedef -Recurse -File -Include *.sh, *.py, *.md, *.txt, *.json) {
    $t = [IO.File]::ReadAllText($f.FullName)
    if ($t.Contains("`r")) { [IO.File]::WriteAllText($f.FullName, $t.Replace("`r`n", "`n"), (New-Object Text.UTF8Encoding $false)) }
}
$satirlar = Get-ChildItem $Hedef -Recurse -File | Where-Object { $_.Name -ne "MANIFEST.sha256" } | Sort-Object FullName | ForEach-Object {
    $goreli = $_.FullName.Substring($Hedef.Length + 1).Replace("\", "/")
    "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $goreli
}
[IO.File]::WriteAllText("$Hedef\MANIFEST.sha256", ($satirlar -join "`n") + "`n", (New-Object Text.UTF8Encoding $false))
Copy-Item "$Hedef\MANIFEST.sha256" "$Bu\MANIFEST.sha256"

$Ust = Split-Path $Hedef -Parent
$Tar = "$Ust\o1-tidl-cozum.tar.gz"
if (Test-Path $Tar) { Remove-Item $Tar }
tar.exe -czf $Tar -C $Ust (Split-Path $Hedef -Leaf)
$h = (Get-FileHash $Tar -Algorithm SHA256).Hash.ToLower()
[IO.File]::WriteAllText("$Bu\paket_sha256.txt", "$h  o1-tidl-cozum.tar.gz`n", (New-Object Text.UTF8Encoding $false))
Write-Host "dosya: $($satirlar.Count)  paket: $Tar"
Write-Host "sha256: $h"
