#!/usr/bin/env bash
# Screenshot tour of the Tape UI, light and dark. Runs on the CI emulator (screens job).
#   A. Home and every Settings screen and sheet, scrolled to the end, fresh install (no mic, no model), light
#      and dark; the hidden Diagnostics & Labs sheet (five taps on the version line) once.
#   B. The voice model is fetched on the runner while A runs and copied into app storage (the same files and
#      paths the in-app downloader writes), so dictation is real: speech comes from the debug-only demo mic
#      (tools/demo/audio/*.pcm), no in-app 1.2 GB download.
#   C. The Hearsay keyboard: idle, holding, finishing, landed (light, then dark).
#   D. The floating mic over the system keyboard: idle, holding, landed + Undo chip. No uiautomator from here
#      on: it registers a UiAutomation, which unbinds the floating mic's accessibility service. The mic key is
#      found from its color in a raw screencap, or from the spot the debug build writes.
#   E. Home's practice box: idle, holding, hands-free, landed + Undo cleanup.
# Env: SKIP_A=1 skips A; LIMIT=<s> is the time budget (long waits are cut short near it).
set -u
P=dev.hearsay.debug
N=dev.offlineflow
UI="python3 tools/ui/ui.py"
A=tools/demo/audio
OUT=shots; mkdir -p $OUT
DEMO=/sdcard/Android/data/$P/files/demo
LIMIT=${LIMIT:-1380}
NOUIA=0
n=0
log() { echo "[$SECONDS s] $*" | tee -a $OUT/timeline.txt; }
left() { echo $((LIMIT - SECONDS)); }
nodialogs() { adb shell am broadcast -a android.intent.action.CLOSE_SYSTEM_DIALOGS >/dev/null 2>&1; }
# Emulator system apps sometimes ANR on CI; dismiss the dialog before a shot (never while the bubble is the subject).
unstick() { [ $NOUIA = 1 ] && { nodialogs; return; }; python3 -c 'import sys; sys.path.insert(0, "tools/ui"); import ui; ui.unstick()'; }
snap() { n=$((n+1)); adb exec-out screencap -p > "$OUT/$(printf %03d $n)-$1.png"; log "shot $1"; }
shot() { sleep ${2:-1.2}; unstick; snap "$1"; }
fast() { snap "$1"; }   # mid-gesture: no settling, no dialog check
screen_sum() { adb exec-out screencap | md5sum | cut -c1-12; }
# Scroll to the end, a shot per screenful, until the screen stops changing.
scroll_all() { local prev cur i; prev=$(screen_sum)
  for i in 2 3 4 5 6; do $UI up; sleep 1.2; cur=$(screen_sum); [ "$cur" = "$prev" ] && break; prev=$cur; shot "$1-$i" 0.2; done; }
bar() {
  adb shell settings put global sysui_demo_allowed 1
  adb shell am broadcast -a com.android.systemui.demo -e command enter >/dev/null
  adb shell am broadcast -a com.android.systemui.demo -e command clock -e hhmm 0941 >/dev/null
  adb shell am broadcast -a com.android.systemui.demo -e command battery -e level 100 -e plugged false >/dev/null
  adb shell am broadcast -a com.android.systemui.demo -e command network -e wifi show -e level 4 -e mobile show -e level 4 -e datatype none >/dev/null
  adb shell am broadcast -a com.android.systemui.demo -e command notifications -e visible false >/dev/null
}
# Force-stopping the app also stops its keyboard, and Android then falls back to another one: with KEEP_IME=1
# the Hearsay keyboard is picked again before the screen opens, so Home reads Ready as it would on a phone.
KEEP_IME=0
app() { adb shell am force-stop $P
  [ $KEEP_IME = 1 ] && { adb shell ime set $P/$N.ime.OfflineFlowIME >/dev/null; sleep 1; }
  adb shell am start -n $P/$N.SettingsActivity --ei tab ${1:-0} >/dev/null; sleep 3; }
prefs() { # extra xml lines
  adb shell am force-stop $P; adb shell run-as $P mkdir -p shared_prefs
  { echo "<?xml version='1.0' encoding='utf-8' standalone='yes' ?>"; echo "<map>"
    echo '    <boolean name="setup_done" value="true" />'; echo "${1:-}"; echo "</map>"; } |
    adb shell "run-as $P sh -c 'cat > shared_prefs/hearsay.xml'"
}
night() { adb shell cmd uimode night $([ $1 = dark ] && echo yes || echo no) >/dev/null; sleep 2; }

adb install -r "$1" || exit 1
for s in window_animation_scale transition_animation_scale animator_duration_scale; do adb shell settings put global $s 0; done
adb shell settings put global hide_error_dialogs 1
adb shell pm grant $P android.permission.POST_NOTIFICATIONS 2>/dev/null
adb shell df -h /data | tee $OUT/disk.txt
bar

# ---------------------------------------------------------------- B (download starts now, in the background)
MODELS=$PWD/models-lfm3; mkdir -p $MODELS
GG=hearsay-lfm3-audio-2b-cleanup-v4-Q4_0.gguf; MM=mmproj-LFM3-Audio-2B-Q4_K_M.gguf
( curl -fsSL -o $MODELS/$GG https://github.com/kushagrakshatri/hearsay/releases/download/model-hearsay-lfm3-audio-2b-cleanup-v4/$GG &&
  curl -fsSL -o $MODELS/$MM https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/main/$MM &&
  ls -l $MODELS > $OUT/models-host.txt && touch $MODELS/.done ) > $OUT/fetch.log 2>&1 &
FETCH=$!

# ---------------------------------------------------------------- A
adb shell pm clear $P >/dev/null
adb shell ime disable $P/$N.ime.OfflineFlowIME >/dev/null 2>&1
prefs
# Stage the model in app storage (outside files/models, so the fresh-install screens stay fresh) once fetched.
( wait_fetch() { for i in $(seq 1 300); do [ -f $MODELS/.done ] && return 0; sleep 2; done; return 1; }
  wait_fetch || { echo "fetch timed out"; exit 1; }
  adb shell run-as $P mkdir -p files/stage
  for f in $GG $MM; do
    adb exec-in "run-as $P sh -c 'cat > files/stage/$f'" < $MODELS/$f
  done
  adb shell run-as $P ls -l files/stage; echo staged ) > $OUT/stage.log 2>&1 &
STAGE=$!

if [ "${SKIP_A:-0}" != 1 ]; then
for mode in light dark; do
  night $mode; bar
  app 0; shot $mode-home
  scroll_all $mode-home
  app 1; shot $mode-settings-1
  scroll_all $mode-settings
  for s in "Floating mic" "Dictionary" "Snippets" "Voice model"; do
    tag=$(echo "$s" | tr 'A-Z ' 'a-z-')
    app 1
    # One shot: these sheets fit on screen, and a swipe that starts above a short sheet dismisses it.
    if $UI tap "$s"; then shot $mode-sheet-$tag 1.5; else log "MISSING sheet $s"; fi
    adb shell input keyevent BACK; sleep 0.5
  done
  if [ $mode = light ]; then
    app 1
    # The version line is the last thing on the page.
    for i in 1 2 3 4 5 6; do $UI up; done
    # The quiet "Hearsay 0.1.0 (N)" line; five taps on it open Diagnostics & Labs.
    xy=$(python3 -c 'import sys; sys.path.insert(0, "tools/ui"); import ui; p = ui.find("Hearsay 0."); print(*p) if p else None')
    if [ -n "$xy" ] && [ "$xy" != None ]; then
      for i in 1 2 3 4 5; do adb shell input tap $xy; done
      shot lab-1 1.5; scroll_all lab
      if $UI tapnoscroll "Cloud services"; then shot lab-cloud-1; scroll_all lab-cloud; adb shell input keyevent BACK; fi
    else log "MISSING version line"; fi
    adb shell input keyevent BACK
  fi
done
fi
log "A done"

# ---------------------------------------------------------------- B: make it ready
wait $STAGE; cat $OUT/stage.log
adb shell am force-stop $P
adb shell run-as $P mkdir -p files/models/lfm3-audio-2b
adb shell run-as $P mv files/stage/$GG files/stage/$MM files/models/lfm3-audio-2b/
adb shell run-as $P ls -l files/models/lfm3-audio-2b | tee $OUT/models.txt
adb shell pm grant $P android.permission.RECORD_AUDIO
adb shell ime enable $P/$N.ime.OfflineFlowIME
adb shell ime set $P/$N.ime.OfflineFlowIME
KEEP_IME=1
night light; bar
app 0; shot ready-light-home 2
adb shell dumpsys input_method | grep -m2 -i "mCurMethodId\|curId=" | tee -a $OUT/timeline.txt
adb logcat -d -s HearsayIme:* | tail -3 | tee -a $OUT/timeline.txt
app 1; shot ready-light-settings-1; scroll_all ready-light-settings
adb shell rm -f $DEMO/next.pcm $DEMO/bubble.txt
head -c 256000 /dev/zero > /tmp/silence.pcm

fieldtext() { adb shell cat $DEMO/field.txt 2>/dev/null | tr '\n' '~'; }
queue() { adb push $A/$1.pcm $DEMO/next.tmp >/dev/null 2>&1 || adb push $1 $DEMO/next.tmp >/dev/null; adb shell mv $DEMO/next.tmp $DEMO/next.pcm; }
clipms() { echo $(( $(stat -c%s $A/$1.pcm) / 32 + 600 )); }
chat() { adb shell am start -f 0x10008000 -n $P/$N.demo.DemoActivity --es scene chat --es name Maya \
  --es m1 "'dinner this week?'" --es m2 "'that new place on Santana Row finally opened'" >/dev/null; sleep 3; }
# Hold the key at $2 for clip $3 with shots mid-hold, then a burst of shots from release until it settles
# (live text arrives while talking; the full stop and any chip last only a few seconds). $4: extra command
# run right after release (e.g. switch field, to provoke Retry).
# Without $5 the burst stops once the demo field holds a finished sentence for 3 shots; with $5 it takes
# exactly that many (Home's box and the Retry case can't be read back without uiautomator).
dictate() { # prefix "x y" clip [after-release command] [shots]
  local pre=$1 xy=$2 clip=$3 then=${4:-} fixed=${5:-} i=0 t last= stable=0
  queue $clip
  adb shell input swipe $xy $xy $(clipms $clip) & local H=$!
  sleep 1.6; fast $pre-holding-1; sleep 1.2; fast $pre-holding-2
  wait $H; [ -n "$then" ] && eval "$then"
  while [ $i -lt ${fixed:-45} ]; do
    i=$((i+1)); fast $pre-after-$(printf %02d $i)
    [ -n "$fixed" ] && continue
    t=$(fieldtext); case "$t" in *[.?!]|*[.?!]~) [ "$t" = "$last" ] && stable=$((stable+1)) || stable=0;; *) stable=0;; esac
    last=$t; [ $stable -ge 3 ] && break
  done
  log "$pre: $i shots after release; field: $(fieldtext)"; sleep 1.5
}
# Tap for hands-free, fed silence so it keeps listening, then tap again to stop.
handsfree() { # prefix "x y"
  queue /tmp/silence.pcm; adb shell input tap $2; sleep 1.2; fast $1-handsfree-1; sleep 1; fast $1-handsfree-2
  adb shell input tap $2; sleep 0.3; fast $1-handsfree-stopped-1; sleep 1; fast $1-handsfree-stopped-2
}

# ---------------------------------------------------------------- C: keyboard
for mode in light dark; do
  [ $(left) -lt 240 ] && { log "SKIP keyboard $mode (time)"; continue; }
  night $mode; bar
  adb shell ime set $P/$N.ime.OfflineFlowIME
  chat; sleep 3; shot kbd-$mode-idle 1
  key=$($UI orange 0.5 1.0)
  [ -z "$key" ] && { adb shell input tap 540 2200; sleep 2; key=$($UI orange 0.5 1.0); }
  log "keyboard key at: $key"
  if [ -n "$key" ]; then
    set -- $key; kx=$1; ky=$2
    dictate kbd-$mode "$key" chat
    handsfree kbd-$mode "$key"
    # The style words (top left of the keyboard, ~97 dp above the key's center): Casual · Polished · Verbatim.
    chat; sleep 3; shot kbd-$mode-idle-2 1
    if [ $mode = light ]; then
      for st in "302 polished" "507 verbatim" "110 casual"; do set -- $st
        adb shell input tap $1 $((ky - 255)); sleep 0.8; fast kbd-light-style-$2; done
    fi
  else log "MISSING keyboard mic key"; fi
  adb shell input keyevent BACK
done

# ---------------------------------------------------------------- D: floating mic over the system keyboard
NOUIA=1
night light; bar
if [ $(left) -gt 150 ]; then
  adb shell ime reset; sleep 1
  KEEP_IME=0
  app 0
  adb shell settings put secure enabled_accessibility_services $P/$N.bubble.BubbleService
  adb shell settings put secure accessibility_enabled 1; sleep 3
  for i in 1 2 3; do
    adb shell dumpsys accessibility | grep -i "Bound services" | grep -qi "floating mic" && break
    adb shell settings put secure enabled_accessibility_services null; sleep 1
    adb shell settings put secure enabled_accessibility_services $P/$N.bubble.BubbleService; sleep 3
  done
  adb shell dumpsys accessibility | grep -iA2 "Bound services" > $OUT/a11y.txt
  adb shell rm -f $DEMO/bubble.txt
  chat
  xy=; for i in $(seq 1 30); do xy=$(adb shell cat $DEMO/bubble.txt 2>/dev/null); [ -n "$xy" ] && break
    [ $i = 10 ] && adb shell input tap $(adb shell cat $DEMO/fieldpos.txt); sleep 0.5; done
  [ -z "$xy" ] && xy=$($UI orange 0.15 0.95)
  log "bubble at: $xy"
  shot bubble-idle 1.5
  if [ -n "$xy" ]; then
    dictate bubble "$xy" chat
    handsfree bubble "$xy"
    # Retry: leave for another box in the same app right after letting go, so the words can't land.
    adb shell rm -f $DEMO/bubble.txt
    chat; for i in $(seq 1 20); do [ -n "$(adb shell cat $DEMO/bubble.txt 2>/dev/null)" ] && break; sleep 0.5; done
    xy=$(adb shell cat $DEMO/bubble.txt 2>/dev/null); [ -z "$xy" ] && xy=$($UI orange 0.15 0.95)
    [ -n "$xy" ] && dictate bubble-retry "$xy" chat "adb shell am start -n $P/$N.demo.DemoActivity --es scene mail >/dev/null" 42
  else log "MISSING bubble"; fi
  # Home and Settings with the floating mic on (screens only; no uiautomator).
  # No force-stop here: it would unbind the accessibility service.
  adb shell am start -n $P/$N.SettingsActivity --ei tab 0 >/dev/null; shot ready-light-home-bubble 3
  adb shell am start -n $P/$N.SettingsActivity --ei tab 1 >/dev/null; shot ready-light-settings-bubble-1 2
  scroll_all ready-light-settings-bubble
  adb shell input keyevent HOME; night dark; bar
  adb shell am start -n $P/$N.SettingsActivity --ei tab 0 >/dev/null; shot ready-dark-home-bubble 3
  adb shell am start -n $P/$N.SettingsActivity --ei tab 1 >/dev/null; shot ready-dark-settings-bubble-1 2
  scroll_all ready-dark-settings-bubble
  night light
  adb logcat -d -s HearsayBubble:* > $OUT/bubble-log.txt 2>&1
  adb shell input keyevent BACK
  adb shell settings put secure enabled_accessibility_services null
else log "SKIP bubble (time)"; fi

# ---------------------------------------------------------------- E: Home practice box
if [ $(left) -gt 120 ]; then
  night light; bar
  # Back to the Hearsay keyboard (ime reset turned it off), so Home reads Ready.
  adb shell ime enable $P/$N.ime.OfflineFlowIME; adb shell ime set $P/$N.ime.OfflineFlowIME
  adb shell settings get secure default_input_method | tee -a $OUT/timeline.txt
  KEEP_IME=1
  for mode in light dark; do
    night $mode; bar
    app 0; shot home-practice-$mode-idle 2
    key=$($UI orange 0.3 0.95); log "practice key at: $key"
    if [ -n "$key" ]; then
      dictate home-practice-$mode "$key" chat "" 50
      handsfree home-practice-$mode "$key"
    else log "MISSING practice key"; fi
    [ $(left) -lt 90 ] && break
  done
fi
if [ $(left) -gt 40 ]; then night dark; app 1; shot ready-dark-settings-1 2; scroll_all ready-dark-settings; fi

adb logcat -d -b crash > "$OUT/crash-log.txt" 2>&1 || true
adb logcat -d > "$OUT/full-log.txt" 2>&1 || true
kill $FETCH 2>/dev/null
log "done: $n shots"
