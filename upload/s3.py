# upload/s3.py

import os
import boto3
import re
from botocore.exceptions import ClientError

from config import Config


def _get_p8_raster(date: int, cfg: Config):
    """
    Gets the path to the WW p8 swe raster for the specified date

    :param date: (YYYYMMDD) Date to get the raster for
    :param cfg: Configuration object containing environment variables set in the .env
    """
    # Select which model run output folder to pull from
    # TODO: provisional vs final
    results_dir = f"{cfg.ww_results_workspace}/{date}_results"
    model_runs = [
        name for name in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, name)) and name != "SNODAS"
    ]
    if not model_runs:
        raise FileNotFoundError(f"No model runs found in WW results directory for {date}.")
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
        raise FileNotFoundError(f"No p8 raster in WW results directory for {date}.")
    print("p8 raster found.")

    return p8


def _get_raster_key(date: int, provisional: bool = True) -> str:
    """
    Builds the raster key for the specified date
    """
    s3_folder = "provisional" if provisional else "final"
    return f"NRT/{s3_folder}/WW_{date}_swe-fusion.tif"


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


def delete_s3_file(date: int, cfg: Config, provisional: bool):
    """
    TODO: docs
    """
    key = _get_raster_key(date, provisional)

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


def upload_swe_raster(date: int, cfg: Config, provisional: bool = True):
    """
    TODO: docs
    """
    uri = upload_to_s3(
        cfg=cfg,
        local_path=_get_p8_raster(date, cfg),
        key=_get_raster_key(date, provisional),
        extra_args={"ServerSideEncryption": "AES256"},
    )
    print(f"Uploaded SWE raster to AWS: {uri}")

if __name__ == "__main__":
    config = Config()
    # print(_get_p8_raster(20261129, config))
    # upload_swe_raster(20261129, config, provisional=True)
    # delete_s3_file(20261129, config, provisional=True)
    print(list_s3_files(cfg=config, prefix="NRT/provisional/"))
