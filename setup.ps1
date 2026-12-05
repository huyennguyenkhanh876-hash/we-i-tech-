# Cai moi truong chay local (chi can chay mot lan).
# Cach chay (PowerShell, dung trong thu muc goc repo):
#     powershell -ExecutionPolicy Bypass -File .\setup.ps1
# Script: tao .venv, cai torch (ban GPU neu may co card NVIDIA), cai requirements.txt, kiem tra GPU, chay test.

Set-Location $PSScriptRoot
$py = ".venv\Scripts\python.exe"

function Check($msg) {
    if ($LASTEXITCODE -ne 0) { Write-Host "LOI: $msg" -ForegroundColor Red; exit 1 }
}

if (-not (Test-Path $py)) {
    Write-Host "1/4 Tao moi truong ao .venv ..."
    python -m venv .venv; Check "khong tao duoc .venv (may da cai Python chua?)"
} else {
    Write-Host "1/4 Da co .venv, bo qua."
}

$hasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($hasNvidia) {
    Write-Host "2/4 Co card NVIDIA: cai torch ban CUDA 12.4 ..."
    & $py -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cu124
} else {
    Write-Host "2/4 Khong thay card NVIDIA: cai torch ban CPU ..."
    & $py -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu
}
Check "cai torch that bai"

Write-Host "3/4 Cai cac thu vien trong requirements.txt ..."
& $py -m pip install --disable-pip-version-check -r requirements.txt; Check "cai requirements.txt that bai"

Write-Host "4/4 Kiem tra GPU va chay test ..."
& $py -c "import torch; print('Thiet bi:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (khong co GPU)')"
& $py -B -m pytest -q -p no:cacheprovider tests; Check "co test khong qua"

Write-Host ""
Write-Host "Xong. Chay thu ca chuoi ablation (buoc 1-4):" -ForegroundColor Green
Write-Host "    .venv\Scripts\python.exe scripts\run_ablation.py --quick"
