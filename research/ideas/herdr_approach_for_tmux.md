# Herdr-style agent notifications for iTerm2 + tmux

Get a macOS notification when an agent in any tmux window finishes or needs input. Clicking it (or pressing a key) takes you straight to the right iTerm2 tab and tmux window.

The problem

The layout is three levels deep:

iTerm2 window
├── tab: repo-A  →  tmux session "repo-A"
│     ├── window 1: claude (refactor)
│     ├── window 2: claude (tests)
│     └── window 3: shell
├── tab: repo-B  →  tmux session "repo-B"
│     ├── window 1: codex
│     └── window 2: claude
└── tab: repo-C  →  ...

Running several agents in parallel this way has a few pain points:

You can't see agent state. An agent that finished five minutes ago looks the same as one still working. Neither iTerm2 nor tmux knows what an agent is, so nothing tells you "done" or "waiting for your approval".
Blocked agents waste time. An agent stuck on a permission prompt sits idle until you happen to check that window. With 5–10 agents, much of their time goes to waiting for you.
You can only see one level at a time. The tmux status bar shows only the windows of the session in the current iTerm tab. To find out what's happening in repo-B you have to switch tabs, then cycle through windows.
Getting there takes two steps. Even once you know which agent needs you, you have to find the right iTerm tab and then the right tmux window inside it. iTerm2 and tmux don't know about each other, so nothing does both in one step.
Polling breaks focus. The fallback is checking every tab and window by hand, which interrupts whatever you were doing and still misses things.

Tools like herdr solve this by rebuilding the multiplexer around agents: they track each agent as working, blocked or done, notify you on changes, and jump to the right pane. The goal here is the same result while keeping iTerm2 + tmux:

Detect state changes reliably, using the agents' own hooks instead of guessing from screen output.
Mark them where you'll see them: tmux status bar icons.
Notify you even when you're in another tab or app: a macOS notification.
Jump in one action, crossing both levels: tmux window and iTerm2 tab.
List everything waiting across all repos in one place: the picker.

## How it works

- **Agent hook → `agent-state`**: tags the tmux window (`@agent_state` = `working` / `done` / `blocked`). For `done` or `blocked` it adds the pane to a queue and sends a notification you can click.
- **`agent-jump`**: selects the tmux window and pane, finds the iTerm2 tab whose tty is attached to that tmux session, and focuses it. Run it by clicking the notification, with `prefix j` (oldest waiting agent), or from a global hotkey.
- **`agent-pick`**: an fzf popup listing agents across all sessions (all repo tabs).
- **Status bar**: icons per window (⏳ working, ✅ done, 🔴 blocked). The mark clears when you focus the pane.

Assumes Claude Code (Codex optional), Homebrew, and scripts in `~/bin`.

## 1. Install dependencies

```bash
brew install terminal-notifier fzf
mkdir -p ~/bin
```

## 2. Scripts

### `~/bin/agent-state`

```bash
#!/usr/bin/env bash
# agent-state <working|done|blocked|seen> [%pane_id]
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
state="$1"; pane="$TMUX_PANE"
[[ "$2" == %* ]] && pane="$2"          # Codex appends a JSON arg; ignore it
[ -n "$pane" ] || exit 0                # not inside tmux
q="$HOME/.cache/agent-queue"; mkdir -p "${q%/*}"; touch "$q"
grep -vxF "$pane" "$q" > "$q.tmp"; mv "$q.tmp" "$q"

case "$state" in
  seen)
    [ "$(tmux show -wqv -t "$pane" @agent_state)" = working ] || tmux set -wu -t "$pane" @agent_state ;;
  working)
    tmux set -w -t "$pane" @agent_state working ;;
  done|blocked)
    tmux set -w -t "$pane" @agent_state "$state"
    echo "$pane" >> "$q"
    where=$(tmux display -p -t "$pane" '#{session_name} › #{window_name}')
    terminal-notifier -title "Agent $state" -message "$where" -group "$pane" \
      -sound Glass -execute "$HOME/bin/agent-jump $pane" >/dev/null 2>&1 & ;;
esac
```

### `~/bin/agent-jump`

```bash
#!/usr/bin/env bash
# agent-jump [%pane_id]   (no arg = oldest waiting agent)
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
q="$HOME/.cache/agent-queue"
pane="${1:-$(head -n1 "$q" 2>/dev/null)}"
[ -n "$pane" ] || { tmux display-message "No agents waiting"; exit 0; }
sess=$(tmux display -p -t "$pane" '#{session_name}' 2>/dev/null) || {
  grep -vxF "$pane" "$q" > "$q.tmp"; mv "$q.tmp" "$q"; exit 0; }   # pane gone
tmux select-window -t "$pane" \; select-pane -t "$pane"
"$HOME/bin/agent-state" seen "$pane"
tty=$(tmux list-clients -t "$sess" -F '#{client_tty}' | head -n1)
[ -n "$tty" ] || exit 0
osascript - "$tty" <<'EOF'
on run argv
  set target to item 1 of argv
  tell application "iTerm2"
    activate
    repeat with w in windows
      repeat with t in tabs of w
        repeat with s in sessions of t
          if tty of s is target then
            select w
            select t
            select s
            return
          end if
        end repeat
      end repeat
    end repeat
  end tell
end run
EOF
```

### `~/bin/agent-pick`

```bash
#!/usr/bin/env bash
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
sel=$(tmux list-windows -a -F '#{?@agent_state,#{pane_id} #{@agent_state} #{session_name}:#{window_index} #{window_name},}' \
      | grep -v '^$' | sort -k2 | fzf --with-nth=2..) || exit 0
"$HOME/bin/agent-jump" "${sel%% *}"
```

Make them executable:

```bash
chmod +x ~/bin/agent-state ~/bin/agent-jump ~/bin/agent-pick
```

## 3. tmux config (`~/.tmux.conf`)

```tmux
set -g focus-events on
set-hook -g pane-focus-in 'run-shell -b "~/bin/agent-state seen #{pane_id}"'

bind j run-shell -b '~/bin/agent-jump'                    # jump to oldest waiting agent
bind a display-popup -E -w 80% -h 50% '~/bin/agent-pick'  # pick from all agents

set -g window-status-format ' #I:#W#{?#{==:#{@agent_state},done}, ✅,}#{?#{==:#{@agent_state},blocked}, 🔴,}#{?#{==:#{@agent_state},working}, ⏳,} '
set -g window-status-current-format '#[reverse] #I:#W#{?#{==:#{@agent_state},working}, ⏳,} '
```

Reload with `tmux source-file ~/.tmux.conf`.

## 4. Agent hooks

### Claude Code (`~/.claude/settings.json`)

```json
{
  "hooks": {
    "UserPromptSubmit": [{ "hooks": [{ "type": "command", "command": "~/bin/agent-state working" }] }],
    "Stop":             [{ "hooks": [{ "type": "command", "command": "~/bin/agent-state done" }] }],
    "Notification":     [{ "hooks": [{ "type": "command", "command": "~/bin/agent-state blocked" }] }]
  }
}
```

`Notification` fires when Claude is waiting for permission or input, so it shows up as 🔴 blocked.

### Codex (`~/.codex/config.toml`)

```toml
notify = ["/Users/<you>/bin/agent-state", "done"]
```

## Things to know

- **Permissions:** the first time you click a notification, macOS asks whether terminal-notifier may control iTerm2. Allow it.
- **Global hotkey:** to jump from anywhere, not just inside tmux, bind `~/bin/agent-jump` to a key with Raycast, skhd or BetterTouchTool.
- **Clearing marks:** a mark clears when you focus the pane, including just clicking the iTerm tab (iTerm reports focus to tmux). If an agent finishes while you're already looking at it, it stays marked until you switch away and back.
- **Detached sessions:** if a repo's tmux session has no iTerm tab attached, the script selects the window but has no tab to bring forward.
- **Clicks not working:** terminal-notifier has been flaky on recent macOS versions. If clicks don't work, swap in `alerter`, which the herdr-focus-notify plugin uses for the same click-to-focus behaviour.

## Alternatives

- **iTerm2 tmux integration (`tmux -CC`):** your tmux windows become native iTerm tabs, so iTerm's own "notify on bell" or "notify when idle" settings and its tab indicators cover much of this with no scripts. You lose the queue and the picker.
- **herdr:** a tmux-like multiplexer built around agents. It tracks working, blocked and done states natively and has its own notifications. You can run it inside your iTerm tabs in place of tmux if you'd rather not maintain scripts.

## Existing code

- [`tmux_status.py`](/helpers_root/dev_scripts_helpers/thin_client/tmux_status.py):
  prints the program and state of every tmux pane
- [`htmux.py`](/helpers_root/helpers/htmux.py): tmux window name management
- [`notify.py`](/helpers_root/dev_scripts_helpers/coding_tools/notify.py):
  tmux blink and macOS notification
