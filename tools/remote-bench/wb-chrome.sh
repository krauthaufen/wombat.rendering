#!/bin/bash
# wb-chrome.sh <amd|nvidia> <port> [extra chromium flags]: a separate Chromium for the wombat WebGL2 measurements
mode=$1; port=$2; shift 2
prof=/tmp/wb-chrome-$mode
pkill -f "user-data-dir=/tmp/wb-chrome-" 2>/dev/null; sleep 2
rm -rf $prof
common="--remote-debugging-port=$port --user-data-dir=$prof --no-first-run --no-default-browser-check --enable-unsafe-webgpu --ignore-gpu-blocklist --disable-gpu-driver-bug-workarounds=0 --disable-background-timer-throttling --disable-renderer-backgrounding --disable-backgrounding-occluded-windows --disable-gpu-vsync --disable-frame-rate-limit"
if [ $mode = nvidia ]; then
  [ -n "$WB_ALL_ICD" ] || export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
  if [ -n "$WB_VK_ONLY" ]; then :; else
  export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia __VK_LAYER_NV_optimus=NVIDIA_only
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
  fi
else
  export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export DRI_PRIME=0
fi
export XDG_RUNTIME_DIR=/run/user/$(id -u) WAYLAND_DISPLAY=wayland-1 DISPLAY=:0 XAUTHORITY=$(ls /run/user/$(id -u)/xauth_* | head -1)
nohup /usr/bin/chromium $common "$@" about:blank > /tmp/wb-chrome-$mode.log 2>&1 &
sleep 4; curl -s http://127.0.0.1:$port/json/version | grep -o '"Browser": "[^"]*"' || { echo "no CDP"; tail -5 /tmp/wb-chrome-$mode.log; }
