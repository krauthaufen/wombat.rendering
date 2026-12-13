param([string]$mode, [int]$port, [string]$extra = "")
# A separate Edge for the wombat WebGL2 measurements; started through WMI so it outlives the ssh session.
Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" | Where-Object { $_.CommandLine -like "*wb-edge-*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep 2
$prof = "C:\Windows\Temp\wb-edge-$mode"
Remove-Item -Recurse -Force $prof -ErrorAction SilentlyContinue
$flags = "--headless=new --remote-debugging-port=$port --user-data-dir=$prof --no-first-run --no-default-browser-check --enable-unsafe-webgpu --ignore-gpu-blocklist --disable-background-timer-throttling --disable-renderer-backgrounding --disable-gpu-vsync --disable-frame-rate-limit $extra about:blank"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "`"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`" $flags" }
Start-Sleep 5
try { (Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$port/json/version").Content | Select-String -Pattern '"Browser": "[^"]*"' | ForEach-Object { $_.Matches[0].Value } } catch { "no CDP: $_" }
