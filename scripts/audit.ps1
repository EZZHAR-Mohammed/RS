Get-Location
git status --short --branch
Get-CimInstance Win32_OperatingSystem | Format-List Caption,Version,TotalVisibleMemorySize,FreePhysicalMemory
Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors
Get-CimInstance Win32_VideoController | Format-List Name
python --version
python -c "import shutil; print(shutil.disk_usage('.'))"
node --version
npm.cmd --version
Get-Command git,psql,docker,pytest,nvidia-smi,ffmpeg,pdflatex -ErrorAction SilentlyContinue
curl.exe -sSI --max-time 10 https://kuairec.com
