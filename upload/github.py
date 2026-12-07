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


def upload_tables(date: int, cfg: Config, provisional: bool = True):
    """
    Uploads the basin-wide and elevation-banded tables to the corresponding GitHub repos.

    :param date: (YYYYMMDD) Date to upload the tables for
    :param cfg: Configuration object containing environment variables set in the .env
    :param provisional: True to upload provisional tables, False to upload final tables
    """
    # Update domain list from the model run csv
    apply_domain_log(date, cfg)

    status = "provisional" if provisional else "final"

    # West-Wide
    for domain in cfg.domain_list:
        if domain == "SNM":
            table_dir = f"{cfg.snm_reports_workspace.format(year=get_water_year(date))}/00_{status}_tables"
        else:
            table_dir = f"{cfg.ww_reports_workspace.format(year=get_water_year(date))}/00_{status}_tables"
        domain_tables = sorted(glob.glob(os.path.join(table_dir, f"{domain}_{date}*_{status}.csv")))

        if not domain_tables:
            print(f"Error - No tables to upload for {domain}. Skipping domain.")

        for table in domain_tables:
            basename = os.path.basename(table)
            link = upload_to_github(
                local_path = table,
                repo = cfg.ww_github_repo if domain != "SNM" else cfg.snm_github_repo,
                repo_path = f"WY_{get_water_year(date)}/{basename}",
                message = f"Automatic upload of {date} tables.",
                token = cfg.github_token,
            )
            if domain == "SNM":
                print(f"Uploaded {table} to Sierras GitHub: {link}")
            else:
                print(f"Uploaded {table} to WestWide GitHub: {link}")



def upload_reports(date: int, cfg: Config):
    """
    # TODO: implement upload_reports and call it in the generate_swe_reports pipeline
    Upload the report pdf to the corresponding GitHub repos.
    Just a placeholder for now so that I remember to implement this later
    """
    pass

if __name__ == "__main__":
    config = Config()
    upload_tables(20261129, config, provisional=True)