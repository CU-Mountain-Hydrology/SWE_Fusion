# upload/s3.py

import os
import boto3
import re
from botocore.exceptions import ClientError

from config import Config
from run.run_R_model import apply_domain_log
from run.utils import get_water_year

def _get_p8_raster(date: int, domain: str, cfg: Config, version: str = "provisional"):
    """
    Gets the path to the WW p8 swe raster for the specified date

    :param date: (YYYYMMDD) Date to get the raster for
    :param domain: "WW" or "SNM"
    :param cfg: Configuration object containing environment variables set in the .env
    :param version: (str) Version of the model ("provisional", "fsca_updated", or "final")
    """
    # Select which model run output folder to pull from
    if domain == "WW":
        results_dir = f"{cfg.ww_results_workspace}/1_{version}/{date}_results"
    elif domain == "SNM":
        results_dir = f"{cfg.snm_results_workspace}/1_{version}/{date}_results"
    else:
        raise ValueError(f"Unknown domain: {domain}. Valid options: 'WW', 'SNM'")
    model_runs = [
        name for name in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, name)) and name != "SNODAS"
    ]
    if not model_runs:
        raise FileNotFoundError(f"No model runs found in {domain} results directory for {date}.")
    chosen_run = None
    for run in model_runs:
        if re.search(r"UseThis", run): # Prioritize directory marked with "UseThis" if it exists
            chosen_run = run
    if not chosen_run:
        chosen_run = model_runs[0]

    # Select p8 layer
    print(f"Searching for p8 swe raster in {date}_results/{chosen_run}")
    p8 = f"{results_dir}/{chosen_run}/p8_{date}_noneg.tif"
    if not os.path.exists(p8):
        raise FileNotFoundError(f"No p8 raster in {domain} results directory for {date}.")
    print("p8 raster found.")

    return p8


def _get_raster_key(date: int, domain: str, provisional: bool = True) -> str:
    """
    Builds the raster key for the specified date
    :param domain: "WW" or "SNM"
    """
    status = "provisional" if provisional else "final"

    if domain == "WW":
        domain_name = "WestUS"
    elif domain == "SNM":
        domain_name = "Sierra"
    else:
        raise ValueError(f"Domain {domain} not recognized. Valid options: 'WW', 'SNM'")
    return f"NRT/WY_{get_water_year(date)}/{domain_name}_{date}_swe-fusion_{status}.tif"


def upload_to_s3(cfg: Config, local_path: str, key: str | None = None, extra_args: dict | None = None):
    key = key or os.path.basename(local_path)

    s3 = boto3.client(
        "s3",
        aws_access_key_id=cfg.aws_access_key_id,
        aws_secret_access_key=cfg.aws_secret_access_key,
        region_name=cfg.aws_region
    )

    try:
        s3.upload_file(local_path, cfg.s3_bucket, key, ExtraArgs=extra_args)
    except ClientError as e:
        raise RuntimeError(f"S3 upload failed: {e}") from e

    return f"s3://{cfg.s3_bucket}/{key}"


def list_s3_files(cfg: Config, prefix: str | None = None) -> list[str]:
    """
    Lists the object keys in the S3 bucket.

    :param cfg: Configuration object containing environment variables set in the .env
    :param prefix: Optional key prefix to filter by (e.g. "NRT/provisional/)
    :return: List of object keys
    """
    s3 = boto3.client(
        "s3",
        aws_access_key_id=cfg.aws_access_key_id,
        aws_secret_access_key=cfg.aws_secret_access_key,
        region_name=cfg.aws_region
    )

    paginator = s3.get_paginator("list_objects_v2")
    page_args = {"Bucket": cfg.s3_bucket}
    if prefix:
        page_args["Prefix"] = prefix

    keys = []
    try:
        for page in paginator.paginate(**page_args):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
    except ClientError as e:
        raise RuntimeError(f"S3 list failed: {e}") from e

    return keys


def delete_s3_file(date: int, cfg: Config, domain: str, provisional: bool):
    """
    TODO: docs
    """
    key = _get_raster_key(date, domain, provisional)

    s3 = boto3.client(
        "s3",
        aws_access_key_id=cfg.aws_access_key_id,
        aws_secret_access_key=cfg.aws_secret_access_key,
        region_name=cfg.aws_region
    )

    try:
        s3.head_object(Bucket=cfg.s3_bucket, Key=key)
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("404", "NoSuchKey", "NotFound"):
            print(f"Nothing to delete, s3://{cfg.s3_bucket}/{key} does not exist.")
        raise RuntimeError(f"S3 existence check failed: {e}") from e

    try:
        s3.delete_object(Bucket=cfg.s3_bucket, Key=key)
    except ClientError as e:
        raise RuntimeError(f"S3 delete failed: {e}") from e

    print(f"Deleted s3://{cfg.s3_bucket}/{key}")


def upload_swe_raster(date: int, cfg: Config, version: str = "provisional"):
    """
    TODO: docs
    """
    if version in ["provisional","fsca_updated"]:
        provisional = True
    elif version == "final":
        provisional = False
    else:
        raise ValueError(f"Invalid version: {version}. Options: 'provisional', 'fsca_updated', 'final'")

    # Upload WW raster
    uri = upload_to_s3(
        cfg=cfg,
        local_path=_get_p8_raster(date, "WW", cfg, version=version),
        key=_get_raster_key(date, "WW", provisional),
        extra_args={"ServerSideEncryption": "AES256"},
    )
    print(f"Uploaded WW SWE raster to AWS: {uri}")

    # Update domain list
    apply_domain_log(date, cfg, version)

    if "SNM" in cfg.domain_list:
        # Upload SNM raster
        uri = upload_to_s3(
            cfg=cfg,
            local_path=_get_p8_raster(date, "SNM", cfg, version=version),
            key=_get_raster_key(date, "SNM", provisional),
            extra_args={"ServerSideEncryption": "AES256"},
        )
        print(f"Uploaded SNM SWE raster to AWS: {uri}")


if __name__ == "__main__":
    config = Config()
    # version="provisional"
    # print(_get_p8_raster(20261129, config, version=version))
    # upload_swe_raster(20261201, config, version=version)
    # delete_s3_file(20261129, config, "WW", provisional=True)
    # print(list_s3_files(cfg=config, prefix="NRT/provisional/"))
