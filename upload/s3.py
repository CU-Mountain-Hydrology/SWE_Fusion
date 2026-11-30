# upload/s3.py

import os
import boto3
import re
from botocore.exceptions import ClientError

from config import Config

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


def upload_swe_raster(date: int, cfg: Config, provisional: bool = True):
    """
    TODO: docs
    """

    if provisional:
        s3_folder = "provisional"
    else:
        s3_folder = "final"

    uri = upload_to_s3(
        cfg=cfg,
        local_path=_get_p8_raster(date, cfg),
        key=f"{cfg.s3_path}/{s3_folder}/WW_{date}_swe-fusion.tif",
        extra_args={"ServerSideEncryption": "AES256"},
    )
    print(f"Uploaded SWE raster to AWS: {uri}")

if __name__ == "__main__":
    config = Config()
    _get_p8_raster(20261111, config)