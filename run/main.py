# run/main.py

import argparse
import logging
import arcpy
import os
from datetime import timedelta
from datetime import datetime as dt
from rich.progress import (
    Progress, SpinnerColumn, BarColumn, TextColumn,
    TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn,
)

from config import Config
from run.checkpoint_manager import CheckpointManager

from download.download_fsca import download_fsca, download_fsca_viirs
from download.download_snodas import download_snodas
from download.download_snowtrax import download_snowtrax
from download.download_sensors import download_sensors
from run.fsca_processing import fsca_processing
from run.fsca_processing_viirs import fsca_processing_viirs
from run.snodas_processing import snodas_processing
from run.sensor_processing import sensor_survey_processing
from run.run_R_model import write_simulation_date, run_R_model, apply_domain_log
from run.utils import make_directories, get_zero_sensors, get_water_year, mark_usethis_useavg
from run.tables_and_layers import ww_tables_and_layers, snm_tables_and_layers
from run.fsca_obs import fsca_obs_viirs
from run.tables import create_provisional_tables
from upload.github import upload_tables
from upload.s3 import upload_swe_raster
# from vetting.sensor_plots import model_vs_sensor

from SWE_Fusion_functions import geopackage_to_shapefile, clear_arcpy_locks

logger = logging.getLogger(__name__)


def run_model(date: int, prompt_user: bool=False, reset_checkpoints: bool=False, version: str = "provisional"):
    """
    This is the master script to automatically run the whole model. Each step is called sequentially, with checkpoints
    in order to resume mid way through in case of a fatal error.

    If you're running this through PyCharm and want to see the pretty progress bar, enable raw terminal output by checking
    Edit Configuration > Modify Options > Emulate terminal in output console

    TODO: look into the root cause necessitating clear_arcpy_locks()
    TODO: add tests to confirm config/.env is set up correctly

    :param date: (YYYYMMDD) Date the model is run on.
    :param prompt_user: Ask the user for confirmation before downloading files. Default: False
    :param reset_checkpoints: Ignore any existing checkpoint for this date and rerun every step. Default: False
    :param version: (str) Version of the model ("provisional", "fsca_updated", or "final")

    """
    # Set up configuration object containing parameters from the .env
    cfg = Config()

    # Get model version
    version_dir = None
    match version:
        case "provisional":
            version_dir = cfg.provisional_dir
        case "fsca_updated":
            version_dir = cfg.fsca_updated_dir
        case "final":
            version_dir = cfg.final_dir
        case _:
            raise ValueError(f"Invalid version '{version}'. Valid options are 'provisional','fsca_updated','final'.")

    # Set ArcPy environment variables
    arcpy.env.overwriteOutput = True # Overwrite existing outputs instead of throwing ERROR 000725

    # Create checkpoint manager that saves the current state and variables to a JSON
    checkpoint_dir = cfg.checkpoint_path.format(water_year=get_water_year(date))
    ckpt = CheckpointManager(date, checkpoint_dir)
    if reset_checkpoints:
        ckpt.reset()

    # Set up progress bar
    total_steps = 14 + (4 if "SNM" in cfg.domain_list else 0) + len(cfg.domain_list)

    with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            transient=False,  # Don't clear bar after completion
    ) as progress:
        task = progress.add_task("Starting SWE Fusion run...", total=total_steps)

        def step(name, description, func, *args, **kwargs):
            """Update progress bar and call checkpoint step"""
            progress.update(task, description=description)
            result = ckpt.run_step(name, func, *args, **kwargs)
            progress.advance(task)
            return result

        def make_progress_callback(base_description):
            """Report sub-progress within a step"""
            def callback(pct):
                progress.update(task, description=f"{base_description} ({pct}%)")
            return callback

        # Download fSCA data
        # fsca_retval = step("download_fsca", "Downloading fSCA data", download_fsca, date, cfg, prompt_user=prompt_user)
        # if fsca_retval == -1 and not os.path.exists(f"{cfg.processed_fsca_path}/{str(date)[:4]}/{date}.tif"):
        #     # No fSCA data was found and this date does not exist, try other method
        #     if cfg.fsca_download_method == "ssh": cfg.fsca_download_method = "ftp"
        #     else: cfg.fsca_download_method = "ssh"
        #     print(f"Reattempting fSCA download using other method: {cfg.fsca_download_method}")
        #     _ = step("download_fsca", "Downloading fSCA data", download_fsca, date, cfg, prompt_user=prompt_user)
        step("download_fsca_viirs", "Download VIIRS fSCA netcdfs",
             download_fsca_viirs,
             water_year=get_water_year(date), cfg=cfg, first=True
        )

        # Download SNODAS data
        step("download_snodas", "Downloading SNODAS data", download_snodas, date, cfg)

        # Download SnowTrax SWE data
        step("download_snowtrax", "Downloading SnowTrax data", download_snowtrax, cfg,
             progress_callback=make_progress_callback("Downloading SnowTrax data")
        )

        # fSCA Processing
        # step("fsca_processing", "Processing fSCA", fsca_processing, date, cfg)
        # MODIS Terra has been decommissioned so we are switching to the VIIRS fSCA products moving forward
        step("fsca_processing_viirs", "Processing VIIRS fSCA",
             fsca_processing_viirs,
             date=date, cfg=cfg, version=version
        )
        clear_arcpy_locks()

        # Set date in text file at SIMULATION_DATE_PATH from the .env
        # This is never read by the automated daily model, only kept for consistency and manual runs.
        step("write_simulation_date", "Writing simulation date", write_simulation_date, date, cfg)

        # Download snow sensor data
        step("download_sensors", "Downloading sensor data", download_sensors, date, cfg)

        # Run model with CCR
        # For WY2027 we are no longer running with CoCoRaHs sensors, at least not automatically
        # _, model_wCCR = step("run_R_model_wCCR", "Running R model with CCR", run_R_model, date=date, isCCR=True, cfg=cfg)
        model_wCCR = None
        # clear_arcpy_locks()

        # Run model without CCR
        _, model_woCCR = step("run_R_model_woCCR", "Running R model without CCR", run_R_model, date=date, isCCR=False, cfg=cfg, first=True)
        clear_arcpy_locks()

        # Update domain list. Not checkpointed so it happens every run.
        apply_domain_log(date, cfg)

        # Disable arcpy parallel processing for SWE Fusion steps
        # TODO: learn why this caused crash and hopefully fix issue so it can run faster
        arcpy.env.parallelProcessingFactor = "0"

        # Create results and report directories
        step("make_directories", "Making results and report directories", make_directories, date, cfg, report_dirs=False, version=version)

        # Download surveys on the first of the month
        # TODO: syrveys may come in throughout the week, only do this for first table of the month
        # TODO: function to download surveys and check if it is different than before in which case run with surveys again
        if dt.strptime(str(date), "%Y%m%d").day == 1:
            # surveys_use="Y"
            # TODO: remove this once surveys can be downloaded
            surveys_use="N"
        else:
            surveys_use="N"

        # Convert geopackage to shapefile for woCCR model run
        # TODO: restructure to just pass cfg directly
        pillow_date = dt.strptime(str(date), "%Y%m%d").strftime("%d%b%Y")
        step(
            "geopackage_to_shapefile", "Converting GPKG to SHP for woCCR",
            geopackage_to_shapefile,
            report_date=str(date), pillow_date=pillow_date, model_run=model_woCCR,
            user=cfg.rmodel_username, domainList=cfg.domain_list, model_workspace=cfg.regress_path,
            results_workspace=f"{cfg.ww_results_workspace}/{version_dir}/{date}_results/",
        )
        clear_arcpy_locks()

        # Process and sort sensors and surveys for WW
        step(
            "sensor_survey_processing_WW", "Processing sensors and surveys for WW",
            sensor_survey_processing,
            date=date, domain="WW", surveys_use=surveys_use, cfg=cfg, version=version
        )
        clear_arcpy_locks()

        # Run SNODAS for WW
        step(
            "snodas_processing_WW", "Processing SNODAS for WW",
            snodas_processing,
            date=date, domain="WW", model_woCCR=model_woCCR, cfg=cfg, version=version,
        )
        clear_arcpy_locks()

        # Tables and Layers WW wCCR/woCCR
        step(
            "ww_tables_and_layers", "Running tables and layers code for WW",
            ww_tables_and_layers,
            date, model_wCCR, model_woCCR, cfg, version=version
        )
        clear_arcpy_locks()

        # Get zero sensors for all domains
        # TODO: why here instead of after sensor download
        if model_wCCR:
            step(
                "get_zero_sensors_all", "Getting zero CCR sensors for all domains",
                get_zero_sensors,
                date=date, domains=cfg.domain_list, model_wCCR=model_wCCR, cfg=cfg, version=version
            )
            clear_arcpy_locks()

        if "SNM" in cfg.domain_list:
            # Process and sort sensors and surveys for SNM
            step(
                "sensor_survey_processing_SNM", "Processing sensors and surveys for SNM",
                sensor_survey_processing,
                date=date, domain="SNM", surveys_use=surveys_use, cfg=cfg, version=version,
            )
            clear_arcpy_locks()

            # Run SNODAS for SNM
            step(
                "snodas_processing_SNM", "Processing SNODAS for SNM",
                snodas_processing,
                date=date, domain="SNM", model_woCCR=model_woCCR, cfg=cfg, version=version,
            )
            clear_arcpy_locks()

            # Tables and Layers SNM wCCR/woCCR
            step(
                "snm_tables_and_layers", "Running tables and layers code for SNM",
                snm_tables_and_layers,
                date, model_woCCR, model_woCCR, cfg, version=version
            )
            clear_arcpy_locks()

            # Get zero sensors for SNM
            if model_wCCR:
                step(
                    "get_zero_sensors_SNM", "Getting zero CCR sensors for SNM",
                    get_zero_sensors,
                    date=date, domains=["SNM"], model_wCCR=model_wCCR, cfg=cfg, version=version
                )
                clear_arcpy_locks()

        # fSCA days since seen ground
        step(
            "fsca_observation", "Analyze the average days since fSCA has seen the ground",
            fsca_obs_viirs,
            date=date, version=version
        )

        # Create provisional tables for both SNM and WW
        step(
            "provisional_tables", "Create provisional tables for WW and SNM",
            create_provisional_tables,
            date=date, cfg=cfg, version=version, model_run=model_woCCR
        )

        # Upload tables to GitHub
        step(
            "upload_tables", "Upload tables to GitHub",
            upload_tables,
            date=date, cfg=cfg, version=version
        )

        # Upload SWE rasters to AWS S3
        step(
            "upload_rasters", "Upload SWE rasters to AWS S3 bucket",
            upload_swe_raster,
            date=date, cfg=cfg, version=version
        )

        # Mark UseThis and UseAvg directories
        # step(
        #     "mark_usethis_useavg", "Tagging directories with UseThis and UseAvg",
        #     mark_usethis_useavg,
        #     date=date, cfg=cfg, version=version
        # )

        ######### Vetting Starts Now #######
        # domain_to_shapefile = {
        #     "SNM": r"W:/data/hydro/SNM_Region_albn83.shp",
        #     "SOCN": r"W:/data/hydro/SOCN_Region_albn83.shp",
        #     "NOCN": r"W:/data/hydro/NOCN_Region_albn83.shp",
        #     "INMT": r"W:/data/hydro/INMT_Region_albn83_woTahoe.shp",
        #     "PNW": r"W:/data/hydro/PNW_Region_albn83_v2.shp",
        # }
        # year = dt.strptime(str(date), "%Y%m%d").year
        # for domain in cfg.domain_list:
        #     if domain == "SNM":
        #         out_path = f"{cfg.snm_reports_workspace.format(year=year)}/{date}_RT_report/model_vs_sensor_{date}_{domain}.png"
        #     else:
        #         out_path = f"{cfg.ww_reports_workspace.format(year=year)}/{date}_RT_report/model_vs_sensor_{date}_{domain}.png"
        #     step(
        #         f"model_vs_sensor_{domain}", f"Plotting model vs sensors for {domain}",
        #         model_vs_sensor,
        #         date=date, cfg=cfg, focal_sampling=True, extent_shapefile=domain_to_shapefile[domain], out_path=out_path,
        #         plot_title=f"Model vs Sensor SWE ({domain}) - {date}", save_stats=True
        #     )


        # Download MODIS true color imagery for SNM report
        # TODO

        # Run completed successfully. Archive the checkpoint so a future run for this same date starts fresh instead of
        # skipping every step. The checkpoint file is moved to {cfg.checkpoint_path}/completed
        ckpt.archive()
        print(f"Run successfully completed for {date}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--date", type=int, help="YYYYMMDD Date the model is run on.")
    parser.add_argument("-u", "--prompt_user", action="store_true",
                        help="Prompt the user before overwriting or automatically selecting files")
    parser.add_argument("-r", "--reset_checkpoints", action="store_true",
                        help="Ignore any existing checkpoint for this date and rerun every step from the start")
    parser.add_argument("-v", "--version", type=str, help="Version to run: 'provisional, 'fsca_updated', 'final'")

    args = parser.parse_args()

    # Check if date was manually passed to script
    if args.date:
        # Sanity checks
        date_d = dt.strptime(str(args.date), "%Y%m%d")
        if date_d > dt.today():
            print(f"Date ({args.date} is in the future! Aborting.")
            exit(1)
    else:
        # Otherwise run model on the prior day
        date_d = dt.today() - timedelta(days=1)

    # Run Model
    run_model(date=args.date, prompt_user=args.prompt_user, reset_checkpoints=args.reset_checkpoints, version=args.version)