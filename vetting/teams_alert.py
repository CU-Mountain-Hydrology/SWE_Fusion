# vetting/teams_alert.py

from datetime import datetime as dt
from html import escape
import requests

from config import Config

SEVERITY = {
    "ok":   {"style": "good",      "color": "Good",      "label": "SUCCESS",         "hex": "#13A10E"},
    "low":  {"style": "good",      "color": "Good",      "label": "LOW SEVERITY",    "hex": "#13A10E"},
    "med":  {"style": "warning",   "color": "Warning",   "label": "MEDIUM SEVERITY", "hex": "#D68A00"},
    "high": {"style": "attention", "color": "Attention", "label": "HIGH SEVERITY",   "hex": "#D13438"},
}


def _escape_md(s: str) -> str:
    # Teams TextBlocks render a markdown subset; keep _ and * from italicizing/bolding
    return s.replace("\\", "\\\\").replace("_", "\\_").replace("*", "\\*")


def _facts(details: dict | None) -> dict:
    facts = {"Time": dt.now().strftime("%Y-%m-%d %H:%M:%S")}
    facts.update(details or {})
    return facts


def build_card_payload(severity: str, title: str, message: str = "",
                       details: dict | None = None, code: str | None = None) -> dict:
    """Adaptive card payload (use with a flow that has a 'Post card' action)."""
    s = SEVERITY[severity]

    body = [
        {
            "type": "Container",
            "style": s["style"],
            "bleed": True,
            "items": [
                {
                    "type": "TextBlock",
                    "text": title,
                    "weight": "Bolder",
                    "size": "Large",
                    "color": s["color"],
                    "wrap": True,
                },
                {
                    "type": "TextBlock",
                    "text": s["label"],
                    "isSubtle": True,
                    "spacing": "None",
                },
            ],
        }
    ]

    if message:
        body.append({"type": "TextBlock", "text": message, "wrap": True})

    if code:
        body.append({
            "type": "Container",
            "style": "emphasis",
            "items": [
                {
                    "type": "TextBlock",
                    "text": _escape_md(line).replace("  ", "\u00a0\u00a0") or " ",  # preserve indentation
                    "fontType": "Monospace",
                    "size": "Small",
                    "wrap": True,
                    "spacing": "None",
                }
                for line in code.splitlines()
            ],
        })

    body.append({
        "type": "FactSet",
        "facts": [{"title": k, "value": str(v)} for k, v in _facts(details).items()],
    })

    return {
        "type": "message",
        "attachments": [{
            "contentType": "application/vnd.microsoft.card.adaptive",
            "content": {
                "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                "type": "AdaptiveCard",
                "version": "1.4",
                "fallbackText": title,
                "msteams": {"width": "Full"},
                "body": body,
            },
        }],
    }


def build_message_payload(severity: str, title: str, message: str = "",
                          details: dict | None = None, code: str | None = None) -> dict:
    """
    HTML message payload (use with a flow that has a 'Post message in a chat or channel'
    action whose Message field is the expression triggerBody()?['message']).
    """
    s = SEVERITY[severity]

    parts = [
        f'<h1><span style="color:{s["hex"]}"><b>{escape(title)}</b></span></h1>',
        f'<span style="color:{s["hex"]}">{escape(s["label"])}</span>',
    ]

    if message:
        parts.append(f"<p>{escape(message).replace(chr(10), '<br>')}</p>")

    if code:
        parts.append(f"<pre><code>{escape(code)}</code></pre>")

    rows = "".join(
        f"<tr><td><b>{escape(str(k))}</b></td><td>{escape(str(v))}</td></tr>"
        for k, v in _facts(details).items()
    )
    parts.append(f"<table>{rows}</table>")

    return {"message": "".join(parts)}


def send_teams_alert(cfg: Config, severity: str, title: str, message: str = "",
                     details: dict | None = None, code: str | None = None,
                     mode: str = "message"):
    """
    Send a model status alert to Microsoft Teams. To set this up, open Teams and go to the channel you want to receive
    alerts in. Go to Channel > Workflows > "Send webhook alerts" > Copy URL. Then paste the url into the .env with
    TEAMS_WEBHOOK_URL=https://...
    Do not publish the link to GitHub or share it publicly as anyone with the link can send messages to the channel.

    The flow behind the webhook must match the mode:
      - "card":    flow uses 'Post card in a chat or channel' reading the card from the trigger body
      - "message": flow uses 'Post message in a chat or channel' with Message = triggerBody()?['message']

    :param cfg: Configuration object containing environment variables set in the .env
    :param severity: Alert severity ("ok", "low", "med", "high")
    :param title: Alert title
    :param message: Text body of the alert
    :param details: Dictionary of tabulated details about the alert
    :param code: Optional multi-line text (traceback, log excerpt) shown in a monospace block
    :param mode: "message" (single HTML message, real preview text) or "card" (adaptive card)

    Example:
        send_teams_alert(cfg, "med", "2026-11-10 Run Succeeded with Issues",
            "Max SWE value exceeds threshold",
            details={"Domain": "PNW", "Max SWE (in)": 3280.04, "Mean SWE (in)": 5.4}
        )
    """
    if mode == "card":
        payload = build_card_payload(severity, title, message, details, code)
    elif mode == "message":
        payload = build_message_payload(severity, title, message, details, code)
    else:
        raise ValueError(f"mode must be 'card' or 'message', got {mode!r}")

    r = requests.post(cfg.teams_webhook_url, json=payload, timeout=15)
    r.raise_for_status()


if __name__ == "__main__":
    import time

    cfg = Config()
    MODE = "message"  # "message" or "card"

    # sample_code = (
    #     "Traceback (most recent call last):\n"
    #     '  File "run_model.py", line 42, in <module>\n'
    #     "    swe = load_domain(domain)\n"
    #     '  File "loader.py", line 17, in load_domain\n'
    #     '    raise ValueError("SWE_max > 3000 <threshold>")\n'
    #     "ValueError: SWE_max > 3000 <threshold>"
    # )
    #
    # send_teams_alert(cfg, "ok", "2026-12-01 Run Succeeded", mode=MODE)
    # time.sleep(3)
    #
    # send_teams_alert(cfg, "low", "2026-12-01 Run Succeeded with Warnings",
    #                  message="Failed to download sensor data for 3 stations",
    #                  details={"SNOTEL": 409, "CDEC": "MRL, PDS"},
    #                  mode=MODE)
    # time.sleep(3)
    #
    # send_teams_alert(cfg, "med", "2026-12-01 Run Succeeded with Issues",
    #                  message="Max SWE value exceeds threshold",
    #                  details={"Domain": "PNW", "Max SWE (in)": 3280.04, "Mean SWE (in)": 5.4},
    #                  mode=MODE)
    # time.sleep(3)
    #
    # send_teams_alert(cfg, "high", "2026-12-01 Domain Failed",
    #                  message="SNM domain failed to run due to too low percentage of sensors with SWE > 0",
    #                  details={"Domain": "SNM", "# Sensors": 111, "# Sensors > 0": 29, "% Sensors > 0": "26.1%"},
    #                  code=sample_code,
    #                  mode=MODE)