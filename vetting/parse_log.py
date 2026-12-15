# vetting/parse_log.py
"""
 Functions to read the latest output log file from a model run, and look for any errors or potential issues that warrant
 being notified about. See vetting/teams_alert.py for how to make the notification.

 Checks for the following issues:
  * Pipeline Stuck (High Severity)
"""

import os
import glob
import re

from config import Config
from run.utils import get_water_year
from run.run_R_model import apply_domain_log
from vetting.teams_alert import send_teams_alert

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} \[")


def _notify(notify: bool, cfg: Config, severity: str, title: str, message: str = "",
            details: dict | None = None, code: str | None = None):
    """
    Wrapper for send_teams_alert() to handle alternately printing to terminal only when notify = False
    """
    if notify:
        send_teams_alert(cfg, severity, title, message, details, code=code)
    else:
        print(f"{severity} severity: {title}")
        print(f"{message}")
        print(f"{details}")
        if code:
            print(code)


def _pipeline_stuck(date, log_file, notify, cfg, version_title):
    low, med, high = [], [], []
    with open(log_file, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    for i, line in enumerate(lines):
        if "PIPELINE STUCK" not in line:
            continue

        # The stderr tail is the untimestamped continuation of this log record
        tail = []
        for nxt in lines[i + 1:]:
            if _TS_RE.match(nxt):
                break
            tail.append(nxt)

        tail = [l for l in tail if l.strip() and l.strip() != "stderr tail:"]
        tail = tail[-cfg.stderr_tail_lines:]
        code = "\n".join(tail)

        _notify(notify, cfg,
                severity="high",
                title=f"{date} {version_title} Model Stuck",
                message=line,
                code=code)
        high += [("Model Stuck", line, code)]
    return low, med, high


def _files_uploaded(date: int, log_file: str, notify: bool, cfg: Config, version: str, version_title: str):
    """
    Check that every domain in the domain list uploaded its tables to GitHub and that the SWE rasters
    were uploaded to AWS.

    Expected uploads:
      * TABLES_PER_DOMAIN table CSVs per domain (GitHub)
      * "WW" raster if any domain other than SNM is in the list (AWS)
      * "SNM" raster if SNM is in the list (AWS)
    """
    TABLES_PER_DOMAIN = 2

    _GITHUB_UPLOAD_RE = re.compile(r"Uploaded .*?([^\\/\s]+\.csv) to \S+ GitHub")
    _AWS_RASTER_RE = re.compile(r"Uploaded (\w+) SWE raster to AWS")


    low, med, high = [], [], []
    date_f = f"{str(date)[:4]}-{str(date)[4:6]}-{str(date)[6:]}"

    with open(log_file, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    # Update domain list to get the domains that should have uploads
    apply_domain_log(date, cfg, version)
    domains = list(cfg.domain_list)

    # Collect what was actually uploaded. Sets of file names so a re-upload within the same log isn't double counted
    table_uploads = {d: set() for d in domains}
    raster_uploads = set()

    for line in lines:
        if "Uploaded" not in line:
            continue

        m = _GITHUB_UPLOAD_RE.search(line)
        if m:
            fname = m.group(1)
            for d in domains:
                if fname.startswith(f"{d}_{date}_"):
                    table_uploads[d].add(fname)
            continue

        m = _AWS_RASTER_RE.search(line)
        if m:
            raster_uploads.add(m.group(1))

    # Which rasters should exist for this run
    expected_rasters = []
    if any(d != "SNM" for d in domains):
        expected_rasters.append("WW")
    if "SNM" in domains:
        expected_rasters.append("SNM")

    table_counts = {d: len(table_uploads[d]) for d in domains}
    failed_domains = [d for d in domains if table_counts[d] < TABLES_PER_DOMAIN]
    failed_rasters = [r for r in expected_rasters if r not in raster_uploads]

    if failed_domains or failed_rasters:
        # Table of successful upload counts for every domain, then each expected raster
        details = dict(table_counts)
        for r in expected_rasters:
            details[f"{r} raster"] = "Yes" if r in raster_uploads else "No"

        problems = []
        if failed_domains:
            problems.append("Missing table uploads: " + ", ".join(
                f"{d} ({table_counts[d]}/{TABLES_PER_DOMAIN})" for d in failed_domains))
        if failed_rasters:
            problems.append("Missing raster uploads: " + ", ".join(failed_rasters))
        message = "\n".join(problems)

        _notify(notify, cfg,
                severity="high",
                title=f"{date_f} {version_title} Upload(s) Failed",
                message=message,
                details=details)
        high += [("Upload(s) Failed", message, details)]

    return low, med, high


def parse_log(date: int, cfg: Config, version: str, notify: bool = True):
    """
    Main function to run all the parsing and send notifications

    :param date: YYYYMMDD Date to parse the logs for
    :param cfg: Configuration object containing environment variables set in the .env. Namely MODEL_RUN_LOG_DIR
    :param notify: True to send teams notifications about errors or potential issues

    """
    date_f = f"{str(date)[:4]}-{str(date)[4:6]}-{str(date)[6:]}"

    version_title = ""
    match version:
        case "provisional":
            version_title = "Provisional"
        case "fsca_updated":
            version_title = "fSCA+"
        case "final":
            version_title = "Final"
        case _:
            raise ValueError(f"Invalid version: {version}.")

    # Open output log
    log_dir = cfg.model_run_log_dir.format(water_year=get_water_year(date))
    logs = glob.glob(os.path.join(log_dir, f"run_{date}_{version}*"))
    if len(logs) == 0:
        print(f"No log files found for {date}. Cannot parse for errors.")
        return

    # Sort logs to get the latest one
    sorted_logs = sorted(
        logs, key=lambda s: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]
    )
    log_file = sorted_logs[-1]
    print(f"Parsing model status from {log_file}")

    # Keep running list of low, medium, and high severity issues
    low = []
    med = []
    high = []

    # Check if the pipeline is stuck
    l, m, h = _pipeline_stuck(date_f, log_file, notify=notify, cfg=cfg, version_title=version_title)
    low += l
    med += m
    high += h

    l, m, h = _files_uploaded(date, log_file, notify=notify, cfg=cfg, version=version, version_title=version_title)
    low += l
    med += m
    high += h


    # TODO: Send alert if low or med warnings exist (high severity already have alerts)

    if not low and not med and not high:
        print("Run succeeded without warnings or issues.")
        if notify:
            # TODO: call _notify instead
            send_teams_alert(cfg, severity="ok", title=f"{date_f} {version_title} Run Succeeded", message="No warnings or issues detected.")

if __name__ == "__main__":
    config = Config()
    parse_log(20261207, config, version="fsca_updated", notify=True)
