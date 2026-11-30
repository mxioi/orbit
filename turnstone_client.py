"""Turnstone REST client -- plain HTTP + polling, no SSE (see ask() docstring
for why). Shared by voice_test.py (push-to-talk CLI) and assistant_app.py
(VAD-driven GUI).
"""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

# Same override pattern as TURNSTONE_TOKEN below: env var first, then a
# local gitignored file, then a placeholder that's obviously not a real
# address (deliberately not this project's own homelab IP, even as a
# "documented default" -- no reason to publish that once this repo is
# public, and it isn't needed for the client to be usable: set the env
# var or drop the real address in .turnstone_console_base once, same as
# the token file).
CONSOLE_BASE = os.environ.get("TURNSTONE_CONSOLE_BASE", "")
if not CONSOLE_BASE:
    _console_base_file = os.path.join(os.path.dirname(__file__), ".turnstone_console_base")
    if os.path.isfile(_console_base_file):
        CONSOLE_BASE = open(_console_base_file, encoding="utf-8").read().strip()
if not CONSOLE_BASE:
    CONSOLE_BASE = "http://your-turnstone-host:8095/v1/api"

# Never hardcode the token here -- it goes into git now. Set it via env var,
# or drop it in a local .turnstone_token file (gitignored) as a fallback.
TURNSTONE_TOKEN = os.environ.get("TURNSTONE_TOKEN", "")
if not TURNSTONE_TOKEN:
    _token_file = os.path.join(os.path.dirname(__file__), ".turnstone_token")
    if os.path.isfile(_token_file):
        TURNSTONE_TOKEN = open(_token_file, encoding="utf-8").read().strip()
if not TURNSTONE_TOKEN:
    raise SystemExit(
        "No Turnstone token found. Set the TURNSTONE_TOKEN env var, or put it "
        "(just the raw ts_... value, nothing else) in a .turnstone_token file "
        "next to this script."
    )

TURNSTONE_MODEL = "voice-fast"  # Qwen3.5-9B, reasoning disabled -- confirmed ~1.6s/turn once warm
# Overridable (ORBIT_PERSONA env var) so a persona that actually lists the
# homelab MCP tools can be used without editing code. "researcher" stays the
# default (matches the "quizzing me / tech info" use case), but note its
# allowlist includes tool_search, which makes MCP tools a *soft* set: the
# model has to search for e.g. mcp__homelab__proxmox_inventory before it can
# call it (an extra round per check). A persona with a hard allowlist that
# names the homelab tools directly answers status questions in one call.
TURNSTONE_PERSONA = os.environ.get("ORBIT_PERSONA", "researcher")
HEADERS = {"Authorization": f"Bearer {TURNSTONE_TOKEN}", "Content-Type": "application/json"}

# Tools this voice client approves without asking. A voice turn has nobody at
# a screen to click "approve", so anything NOT on this list is denied
# automatically in ask() (see _deny_pending_approval) instead of leaving the
# turn stuck in Turnstone's "approval" state until ask() times out -- which is
# exactly what happened before this list included the homelab tools: a
# status question made the model call an MCP tool, the workstream waited for
# an approval that could never come, and the user heard nothing for 120s.
#
# Builtins: the researcher persona's original read-only set. Homelab: the
# read-only checks from the homelab MCP server (Proxmox, unraid, Docker,
# Uptime Kuma, Plex, backups, Vault, AD/DNS, wiki...). Deliberately NOT
# included: vuln_record and vuln_mitigation, which write to the CVE tracker.
# Names are matched exactly by Turnstone (no wildcards).
_BUILTIN_TOOLS = ["read_file", "search", "web_fetch", "web_search", "recall", "memory", "tool_search"]
_HOMELAB_READONLY_TOOLS = [
    "ad_health", "apt_policy", "ca_health", "capacity_report", "cmdb_drift", "cmdb_find",
    "dhcp_status", "dns_health", "dns_lookup", "doc_excerpt", "docker_ps", "duplicati_status",
    "entra_sync_health", "exchange_health", "gpo_overview", "homelab_snapshot", "k3s_health",
    "lancache_stats", "m365_health", "plex_health", "proxmox_inventory", "proxmox_storage",
    "relay_health", "ssh_cert_renewal_log", "tailscale_status", "unraid_storage",
    "uptime_kuma_down", "vault_status", "vaultwarden_health", "vuln_group", "vuln_summary",
    "watchtower_report", "wazuh_agents", "wazuh_alerts", "wazuh_health", "wazuh_sca",
    "wazuh_vulnerabilities", "wifi_auth_health", "wifi_auth_report", "wiki_page", "wiki_search",
    "zammad_open_tickets", "zammad_stack",
]
VOICE_AUTO_APPROVE_TOOLS = _BUILTIN_TOOLS + [f"mcp__homelab__{t}" for t in _HOMELAB_READONLY_TOOLS]

# Prepended to the FIRST message of each conversation (the persona prompt is
# server-side and shared with text use, so voice rules travel with the
# conversation instead). Learned from the phone version of Orbit (FreePBX
# extension), where a 9B model otherwise: answered "is X ok?" from
# imagination instead of checking, said "let me check" and then didn't,
# padded every reply with "anything else?", and invented facts about the
# homelab. Kept short -- long prompts dilute.
VOICE_RULES = (
    "[Voice mode: your reply is read aloud by text-to-speech. Answer in one to three short, plain "
    "sentences: no lists, markdown, emojis, IDs or IP addresses unless asked. For any question about "
    "the current state of something (is it up, what's running, how much space, any errors), call the "
    "right tool first and answer from its result; never answer live status from memory. Never say you "
    "will check something without calling the tool in the same turn. Don't end with offers of more help.]"
)

# Optional local facts about YOUR environment (gitignored -- keeps homelab
# specifics out of this public repo). One short paragraph is plenty, e.g.
# what your hosts are called and what runs where; it stops the model
# inventing an answer to "tell me about my setup".
_FACTS_FILE = os.path.join(os.path.dirname(__file__), ".orbit_facts.txt")
VOICE_FACTS = open(_FACTS_FILE, encoding="utf-8").read().strip() if os.path.isfile(_FACTS_FILE) else ""

# "Let me check the nodes." with no tool call behind it -- the turn ends and
# nothing ever comes back. Seen repeatedly on the phone version.
_PROMISE_RE = re.compile(
    r"\b(let me|i'?ll|i will|i'?m going to|one moment|give me a (moment|second))\b.{0,40}"
    r"\b(check|look|pull|find|see|get|fetch)", re.I)

# Set after create_conversation() -- interactive workstreams live on a
# node (turnstone-server), not in-process on the console like
# coordinators. Events/send must go to the node directly.
TURNSTONE_BASE = CONSOLE_BASE


def _call(method, path, body=None, params=None, base=None):
    url = (base or TURNSTONE_BASE) + path
    if params:
        url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode()
        return resp.status, (json.loads(raw) if raw else {})


def create_conversation(model="", persona=TURNSTONE_PERSONA, first_message="", on_poll=None, on_tool=None):
    """Create a real interactive workstream (not a coordinator) routed to
    an actual turnstone-server node. Sets the module-level TURNSTONE_BASE
    to that node's own URL -- events/send for interactive workstreams
    must go directly to the owning node, not the console's proxy.

    Unlike the coordinator path, initial_message here did NOT reliably
    auto-send in testing (message_count stayed 0) -- so this always
    explicitly sends via watch-then-send on the node, same ordering as
    the coordinator fix, which is not vulnerable to the coordinator's
    worker-thread startup race since interactive workstreams don't queue
    at a "tool-result seam."
    """
    global TURNSTONE_BASE
    # auto_approve_tools (not blanket auto_approve) -- persists for every
    # future tool call on this ws, but scoped to exactly the researcher
    # persona's own tool_allowlist (read-only/informational: no bash, no
    # writes, nothing destructive). A blanket auto_approve=True would also
    # silently cover any tool a future persona/config change adds, which
    # is a broader grant than this task actually needs.
    #
    # The list now also covers the homelab MCP server's read-only checks --
    # see VOICE_AUTO_APPROVE_TOOLS for what's in it, what's deliberately
    # left out, and why an unlisted tool is denied rather than left waiting.
    body = {
        "persona": persona,
        "auto_approve_tools": VOICE_AUTO_APPROVE_TOOLS,
    }
    if model:
        body["model"] = model
    status, resp = _call("POST", "/route/workstreams/new", body, base=CONSOLE_BASE)
    if status not in (200, 201):
        raise SystemExit(f"create failed: {status} {resp}")
    ws_id = resp["ws_id"]
    node_url = resp["node_url"]

    # The console picks node_url and hands it back -- don't blindly trust
    # a server-supplied URL as the target for every subsequent authenticated
    # call (that's a straight SSRF/token-exfiltration path if the console
    # were ever compromised or pointed at something untrusted). Constrain
    # to hosts we actually expect this homelab's single node to report.
    node_host = urllib.parse.urlparse(node_url).hostname
    # Derived from CONSOLE_BASE (not a second hardcoded copy of the IP) so
    # overriding TURNSTONE_CONSOLE_BASE for a different deployment doesn't
    # leave this allowlist pointed at the wrong host.
    allowed_hosts = {"turnstone", urllib.parse.urlparse(CONSOLE_BASE).hostname, "127.0.0.1", "localhost"}
    if node_host not in allowed_hosts:
        raise SystemExit(
            f"refusing to send credentials to unexpected node_url host {node_host!r} "
            f"(expected one of {allowed_hosts}) -- got node_url={node_url!r}"
        )

    TURNSTONE_BASE = node_url.rstrip("/") + "/v1/api"
    if first_message:
        return ws_id, ask(ws_id, voice_preamble() + first_message, on_poll=on_poll, on_tool=on_tool)
    return ws_id, ""


def voice_preamble():
    """Voice rules (+ local facts, if any) to put in front of the first
    message of a conversation. See VOICE_RULES / VOICE_FACTS."""
    facts = f"[About my environment: {VOICE_FACTS}]\n" if VOICE_FACTS else ""
    return VOICE_RULES + "\n" + facts


def ask(ws_id, message, timeout_s=120, poll_interval=0.5, on_poll=None, on_tool=None):
    """Send a message and get the spoken answer, catching the "I'll check"
    non-answer (see _PROMISE_RE).

    on_tool: optional callback, called once with each tool name (e.g.
    "mcp__homelab__proxmox_inventory") the moment the turn is seen calling
    it -- the GUI uses it to say a short "Checking Proxmox..." filler
    instead of sitting in silence (see tts.FillerVoice).

    If the reply promises a check ("let me look at the nodes") but no tool
    ran during the turn, the model stopped before doing the work and the
    caller would otherwise just hear the promise and then nothing. Send one
    nudge to the same workstream and use that answer instead.
    """
    tools_seen = set()

    def _track(name):
        tools_seen.add(name)
        if on_tool:
            on_tool(name)

    answer = _ask_once(ws_id, message, timeout_s, poll_interval, on_poll, _track)
    if answer and not tools_seen and _PROMISE_RE.search(answer):
        print(f"[turnstone] reply promised a check but called no tool -- nudging: {answer!r}")
        nudged = _ask_once(ws_id, "Go ahead and check now using the right tool, then give me the answer.",
                           timeout_s, poll_interval, on_poll, _track)
        answer = nudged or answer
    return answer


def _tool_names(msg):
    """Tool names in one workstream message: an assistant row's tool_calls
    (OpenAI shape, stored as a list or a JSON string), or a tool-result
    row's tool_name. Defensive about shape -- this endpoint's field names
    have surprised us before (see _ask_once's notes on _event_id)."""
    names = []
    calls = msg.get("tool_calls")
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except ValueError:
            calls = None
    for c in calls or []:
        name = (c.get("function") or {}).get("name") if isinstance(c, dict) else None
        if name:
            names.append(name)
    if msg.get("role") == "tool" and msg.get("tool_name"):
        names.append(msg["tool_name"])
    return names


def _deny_pending_approval(ws_id):
    """The workstream is waiting for a human to approve a tool call that's
    not in VOICE_AUTO_APPROVE_TOOLS. Nobody is at a screen during a voice
    turn, so deny it with a reason the model can act on (answer without it,
    or use a listed tool) instead of hanging until timeout."""
    try:
        _call("POST", f"/workstreams/{ws_id}/approve", {
            "approved": False,
            "feedback": "Voice mode: only read-only tools are allowed. Answer without this tool, "
                        "or use one of the read-only homelab tools.",
        })
        print("[turnstone] denied a tool call that needs approval (voice mode is read-only)")
    except urllib.error.URLError as e:
        print(f"[turnstone] could not deny pending approval: {e!r}")


def _ask_once(ws_id, message, timeout_s=120, poll_interval=0.5, on_poll=None, on_tool=None):
    """Send a message and poll for the response instead of trusting SSE.

    SSE turned out to have a real subscribe/publish race that survived
    multiple fix attempts (confirmed on both coordinator AND plain
    interactive workstreams -- not kind-specific, a race in the event
    stream itself), causing responses to arrive empty or bleed into the
    NEXT turn's window. History polling sidesteps it entirely: /send is
    fire-and-forget, and /cluster/ws/{id}/detail's `live.state` plus
    `tail` reliably reflect ground truth regardless of SSE delivery.
    Trades away live token-by-token progress for actually being correct
    every time -- the right trade for a voice assistant that only needs
    the final text to speak, not a live-updating transcript.

    on_poll: optional zero-arg callback invoked once per poll tick (GUI
    callers use this instead of the CLI's print('.') to keep the caller
    from needing to know about polling internals).
    """
    # limit must cover the WHOLE conversation so far, not just the last
    # message -- with a small limit, older assistant rows fall outside
    # ids_before and look "new" to the completion check below, so the
    # poll loop can grab a stale reply from 2+ turns back before the
    # actual fresh one exists yet. Confirmed live: turns 3 and 4 of a
    # 4-turn conversation returned turn 1 and 2's exact text, instantly.
    _, hist_before = _call("GET", f"/workstreams/{ws_id}/history", params={"limit": 1000})
    ids_before = {m.get("event_id") for m in hist_before.get("messages", [])}

    _call("POST", f"/workstreams/{ws_id}/send", {"message": message})

    seen_tool_names = set()
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        time.sleep(poll_interval)
        if on_poll:
            on_poll()
        _, detail = _call(
            "GET", f"/cluster/ws/{ws_id}/detail", params={"message_limit": 15}, base=CONSOLE_BASE
        )
        # NOTE: this endpoint's message dicts use "messages" (not "tail"
        # per the docs) and "_event_id" (underscore-prefixed, unlike
        # /history's bare "event_id") -- confirmed against a live response.
        #
        # A new assistant row with non-empty content is NOT a reliable
        # completion signal on its own -- the researcher persona can emit
        # a row that's simultaneously a text preamble AND a tool call
        # (e.g. "The web search tool is having network issues, let me
        # check memory..." with a tool_call attached), which has non-empty
        # content but isn't the real answer; the actual answer can arrive
        # in a LATER row up to ~10s afterward once the tool result comes
        # back. Confirmed live via a raw diagnostic dump of this exact
        # endpoint through a real tool-using turn -- grabbing the first
        # new non-empty row returned the preamble, not the answer.
        #
        # `live.state` is the real ground truth: it stays "thinking"
        # through every tool-call round and only goes "idle" once the
        # whole turn (including all tool calls) has actually settled --
        # confirmed against the same live dump. Wait for that, THEN take
        # the last (not first) new non-empty assistant row, since a turn
        # can emit several assistant rows in sequence and only the last
        # one is guaranteed to be the final answer.
        # `detail.get("live", {})` isn't enough on its own -- the default
        # only applies when the key is MISSING, and "live" can be present
        # but explicitly None (confirmed live: AttributeError on a fresh
        # workstream's very first poll, before the server has attached any
        # live-state object yet). `or {}` also covers the None case.
        state = (detail.get("live") or {}).get("state")

        # Report tool calls as they show up (for the "Checking X..." filler,
        # and so ask() knows whether the turn actually checked anything).
        for msg in detail.get("messages", []):
            if msg.get("_event_id") in ids_before:
                continue
            for name in _tool_names(msg):
                if name not in seen_tool_names:
                    seen_tool_names.add(name)
                    if on_tool:
                        on_tool(name)

        if state == "approval":
            _deny_pending_approval(ws_id)
            continue
        if state != "idle":
            continue

        new_assistant_msgs = [
            msg for msg in detail.get("messages", [])
            if msg.get("role") == "assistant" and msg.get("_event_id") not in ids_before
            and msg.get("content", "").strip()
        ]
        if new_assistant_msgs:
            return new_assistant_msgs[-1].get("content", "")
        # live.state is idle but no new assistant content yet -- likely
        # caught between /send landing and the server picking it up
        # (state hasn't flipped to "thinking" yet). Keep polling.

    return ""


def close_conversation(ws_id):
    try:
        _call("POST", f"/workstreams/{ws_id}/close", {})
    except urllib.error.URLError:
        pass
