# upload/github.py

import base64
import os
import requests
import glob

from config import Config
from run.run_R_model import apply_domain_log
from run.utils import get_water_year

def upload_to_github(
    local_path: str,
    repo: str,            # "owner/repo"
    repo_path: str,       # destination path in the repo, e.g. "data/output.csv"
    branch: str = "main",
    message: str = "Automated file upload",
    token: str | None = None,
):
    """
    To be able to upload files to GitHub using this function, you must first create a personal access token with
    "Contents: Read and write" on the target repo. Then set it with 'export GITHUB_TOKEN=ghp_...' or alternatively
    set it in the .env which is then passed directly as the token string.
    """
    token = token or os.environ["GITHUB_TOKEN"]
    url = f"https://api.github.com/repos/{repo}/contents/{repo_path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }

    with open(local_path, "rb") as f:
        content = base64.b64encode(f.read()).decode("utf-8")

    # If the file already exists, we need its SHA to update it
    sha = None
    r = requests.get(url, headers=headers, params={"ref": branch})
    if r.status_code == 200:
        sha = r.json()["sha"]

    payload = {"message": message, "content": content, "branch": branch}
    if sha:
        payload["sha"] = sha

    r = requests.put(url, headers=headers, json=payload)
    r.raise_for_status()
    return r.json()["content"]["html_url"]


def upload_tables(date: int, cfg: Config, version: str = "provisional"):
    """
    Uploads the basin-wide and elevation-banded tables to the corresponding GitHub repos.

    "fsca_updated" tables are uploaded under the "provisional" filename, overwriting
    the provisional tables already on GitHub.

    :param date: (YYYYMMDD) Date to upload the tables for
    :param cfg: Configuration object containing environment variables set in the .env
    :param version: (str) Version of the model ("provisional", "fsca_updated", or "final")
    """
    if version not in ["provisional", "fsca_updated", "final"]:
        raise ValueError(f"Unknown version: {version}")

    # Update domain list from the model run csv
    apply_domain_log(date, cfg, version)

    status = "final" if version == "final" else "provisional"
    water_year = get_water_year(date)

    if version == "fsca_updated":
        message = f"Overwriting {date} provisional tables with updated fSCA."
    else:
        message = f"Automatic upload of {date} tables."

    # West-Wide
    for domain in cfg.domain_list:
        if domain == "SNM":
            workspace = cfg.snm_reports_workspace
            repo = cfg.snm_github_repo
            repo_label = "Sierras"
        else:
            workspace = cfg.ww_reports_workspace
            repo = cfg.ww_github_repo
            repo_label = "WestWide"

        table_dir = f"{workspace.format(year=water_year)}/00_{status}_tables"
        domain_tables = sorted(glob.glob(os.path.join(table_dir, f"{domain}_{date}*_{version}.csv")))

        if not domain_tables:
            print(f"Error - No tables to upload for {domain}. Skipping domain.")

        for table in domain_tables:
            basename = os.path.basename(table)
            # Only changes the name for fsca_updated files
            upload_name = basename.replace("_fsca_updated.csv", "_provisional.csv")

            link = upload_to_github(
                local_path = table,
                repo = repo,
                repo_path = f"WY_{water_year}/{upload_name}",
                message = message,
                token = cfg.github_token,
            )
            print(f"Uploaded {table} to {repo_label} GitHub: {link}")


def upload_reports(date: int, cfg: Config):
    """
    # TODO: implement upload_reports and call it in the generate_swe_reports pipeline
    Upload the report pdf to the corresponding GitHub repos.
    Just a placeholder for now so that I remember to implement this later
    """
    pass

if __name__ == "__main__":
    config = Config()
    upload_tables(20261129, config, version="provisional")