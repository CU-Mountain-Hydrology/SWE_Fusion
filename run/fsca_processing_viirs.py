"""
TODO: refactor config variables to be pulled from .env
"""

import time
import arcpy
from arcpy.sa import *
import os
import xarray as xr
import pandas as pd
import numpy as np
from datetime import datetime as dt
from datetime import timedelta
import rasterio
from rasterio.merge import merge

from SWE_Fusion_functions import create_mean_layer
from download.download_fsca import download_fsca_viirs
from run.utils import get_water_year
from config import Config

arcpy.env.overwriteOutput = True

tile_list = ['h08v04', 'h08v05', 'h09v04', 'h09v05', 'h10v04']
netCDFs_og = "H:/WestUS_Data/Rittger_data/fsca_VIIRS/NRT_NetCDFs/"
output_fscaWS = "H:/WestUS_Data/Rittger_data/fsca_VIIRS/NRT_FSCA_WW_N83/"
netCDF_WS= "H:/WestUS_Data/Rittger_data/fsca_VIIRS/NRT_NetCDFs/netcdf/"
SinuModisProj = r"M:/SWE/WestWide/data/basemap/CoordinateSystems/Sinusodial_MODIS_custom_ET.prj"
proj_in = arcpy.SpatialReference(SinuModisProj)
snap_raster = "M:/SWE/WestWide/data/boundaries/SnapRaster_geon83.tif"
extent = rf"M:/SWE/WestWide/data/boundaries/Margulis_domain_geon83.shp"
proj_out = arcpy.SpatialReference(4269)

def calculate_dmfsca(
        fSCA_folder,
        DMFSCA_folder,
        fsca_version,
        wateryear_start,
        process_start_date,
        process_end_date
):
    """
    Calculate Daily Mean fSCA using incremental weighted average.
    Matches R code logic for efficiency.
    """

    # Build date -> filepath mapping (checking ALL necessary calendar years)
    raster_dict = {}

    # Determine which calendar years we need to scan
    years_to_check = set()
    current = wateryear_start
    while current <= process_end_date:
        years_to_check.add(current.year)
        current += timedelta(days=1)

    print(f"Water year: {wateryear_start.year}")
    print(f"Processing: {process_start_date.strftime('%Y-%m-%d')} to {process_end_date.strftime('%Y-%m-%d')}")
    print(f"Scanning calendar years: {sorted(years_to_check)}\n")

    # Scan all relevant year folders for INPUT files
    for year in sorted(years_to_check):
        year_folder = os.path.join(fSCA_folder, str(year))

        if not os.path.exists(year_folder):
            print(f"Input folder not found: {year_folder}")
            continue

        print(f"canning input: {year_folder}")
        raster_files = sorted([
            f for f in os.listdir(year_folder)
            if f.endswith(f"_{fsca_version}.tif")
        ])

        for f in raster_files:
            try:
                date_str = f[:8]
                file_date = dt.strptime(date_str, "%Y%m%d")
                raster_dict[file_date] = os.path.join(year_folder, f)
            except ValueError:
                print(f"Could not parse date: {f}")
                continue

    # Filter to water year dates
    sorted_dates = sorted([d for d in raster_dict.keys()
                           if wateryear_start <= d <= process_end_date])

    if not sorted_dates:
        print("\nERROR: No valid input files found!")
        return

    print(f"\nFound {len(sorted_dates)} input files")
    print(f"Date range: {sorted_dates[0].strftime('%Y-%m-%d')} to {sorted_dates[-1].strftime('%Y-%m-%d')}\n")

    files_created = 0
    current_output_year = None
    current_output_folder = None

    # LOOP THROUGH EACH DATE
    for current_date in sorted_dates:
        if current_date < process_start_date:
            continue

        # DYNAMIC OUTPUT FOLDER: Changes when year changes
        output_year = current_date.year

        # If year changed, create new output folder
        if output_year != current_output_year:
            current_output_year = output_year
            current_output_folder = os.path.join(DMFSCA_folder, str(output_year))
            os.makedirs(current_output_folder, exist_ok=True)
            print(f"YEAR CHANGED → Now processing {output_year}")
            print(f"Output folder: {current_output_folder}")

        current_str = current_date.strftime('%Y%m%d')
        output_file = os.path.join(current_output_folder, f"dmfsca_{current_str}_{fsca_version}.tif")

        # Skip if exists
        if os.path.exists(output_file):
            print(f"Already exists: {current_str}")
            continue

        # =====================================================================
        # CASE 1: Oct 1 (dmfsca = fsca)
        # =====================================================================
        if current_date == wateryear_start:
            with rasterio.open(raster_dict[current_date]) as src:
                profile = src.profile
                data = src.read(1)

            with rasterio.open(output_file, 'w', **profile) as dst:
                dst.write(data, 1)

            print(f"Oct 1 (dmfsca=fsca): {current_str}")
            files_created += 1
            continue

        # =====================================================================
        # CASE 2: All other days (weighted average)
        # =====================================================================
        yesterday = current_date - timedelta(days=1)
        yesterday_year = yesterday.year
        yesterday_str = yesterday.strftime('%Y%m%d')

        # Yesterday's dmfsca might be in DIFFERENT YEAR FOLDER!
        yesterday_output_folder = os.path.join(DMFSCA_folder, str(yesterday_year))
        yesterday_dmfsca = os.path.join(yesterday_output_folder, f"dmfsca_{yesterday_str}_{fsca_version}.tif")

        if not os.path.exists(yesterday_dmfsca):
            print(f"Skipping {current_str} (missing {yesterday_str})")
            print(f"Expected: {yesterday_dmfsca}")
            continue

        # Read yesterday's dmfsca
        with rasterio.open(yesterday_dmfsca) as src:
            dmfsca_yesterday = src.read(1).astype(np.float32)
            profile = src.profile
            nodata = src.nodata if src.nodata is not None else -9999

        # Read today's fsca
        with rasterio.open(raster_dict[current_date]) as src:
            fsca_today = src.read(1).astype(np.float32)

        # Calculate: dmfsca = (dmfsca_yesterday × i + fsca_today) / (i + 1)
        days_from_start = (current_date - wateryear_start).days

        # Handle nodata
        mask_yesterday = (dmfsca_yesterday == nodata) | np.isnan(dmfsca_yesterday)
        mask_today = (fsca_today == nodata) | np.isnan(fsca_today)

        dmfsca_calc = np.where(mask_yesterday, 0, dmfsca_yesterday)
        fsca_calc = np.where(mask_today, 0, fsca_today)

        # Weighted average
        dmfsca_today = (dmfsca_calc * days_from_start + fsca_calc) / (days_from_start + 1)

        # Restore nodata
        dmfsca_today = np.where(mask_yesterday & mask_today, nodata, dmfsca_today)

        # Write
        profile.update(dtype=rasterio.float32, nodata=nodata)
        with rasterio.open(output_file, 'w', **profile) as dst:
            dst.write(dmfsca_today.astype(np.float32), 1)

        print(f"Created: {current_str} (day {days_from_start + 1})")
        files_created += 1

    print(f"COMPLETE: Created {files_created} DMFSCA files")

def fsca_processing_tif_viirs(start_date, end_date, version, netCDF_WS, tile_list, output_fscaWS, proj_in, snap_raster, extent, proj_out, cfg: Config):
    """
        This code requires the user to download the NetCDF tiles from SnowToday and place them in the correct folder.
        TKTK This code should add a prompt that if the files are not in the correct folder, it will add a prompt. Ask Eric

        Once the folders are in the correct places, it will reprojects, mosiac, and process to a GeoTIFF for use in the
        CU Boulder LRM model. This will go from a Sinusodial MODIS projection to a GCS NAD83 projection. This function
        uses ArcPy and requires the proper license.

        Parameters:
            start_date (dt object): e.g. dt(2025, 5, 26)
            start_date (dt object): e.g. dt(2025, 5, 28)
            netCDF_WS (str): Directory where the NetCDFs files are located. This should contain the tile folders
            tile_list (list, str): This is the list of the strings og the various tiles from MODIS. This includes ['h08v04', 'h09v04... etc.]
            output_fscaWS (str): Directory where the processing is output is held. This function creates three sub-directories to hold the intermediary processed data.
            proj_in (arcpy proj str): This is the MODIS Sinusodial projection string that will be used to define the projection of the tiles.
            snap_raster (str): This is a reference raster that has the same cell size, cell alignment, extent, and CRS as the desired output.
            extent (str): This is the extent of the final raster
            proj_out (arcpy proj Spatial Reference): This is the projection string that will be used to define the output. This would likely be GCS NAD83 for the CU Boulder LRM model.
        """

    proj_out = proj_out
    proj_in = proj_in

    while start_date <= end_date:
        print("\n")
        time.sleep(10)
        arcpy.env.workspace = None
        arcpy.ResetEnvironments()

        yyyymmddd = start_date.strftime("%Y%m%d")
        yyyymmddd_str = str(yyyymmddd)
        print(f"Working on {yyyymmddd} fSCA file")
        current_year = start_date.year

        server = os.path.join(output_fscaWS, str(current_year))
        out_intermediary = os.path.join(server, "intermediary")
        out_files_mos = os.path.join(server, "outTifs")
        out_projected = os.path.join(server, "projected")

        os.makedirs(out_intermediary, exist_ok=True)
        os.makedirs(out_files_mos, exist_ok=True)
        os.makedirs(out_projected, exist_ok=True)

        # NetCDF and output paths
        water_year = get_water_year(yyyymmddd)
        netCDF_list = [os.path.join(netCDF_WS, tile, str(current_year),
                                    f"{tile}_WY{water_year}_VIIRS_{yyyymmddd_str}_{version}.nc")
                       for tile in tile_list]

        outTIF_list = [os.path.join(out_intermediary, f"{tile}_VIIRS_{yyyymmddd_str}_V1_{version}.tif")
                       for tile in tile_list]

        # Convert NetCDF to GeoTIFF
        for netCDF, geotif in zip(netCDF_list, outTIF_list):
            print(f"Processing {netCDF}")
            layer_name = f"{geotif[:-4]}_layer"
            arcpy.MakeNetCDFRasterLayer_md(netCDF, "fsca", "x", "y", layer_name, "", "", "BY_VALUE", "CENTER")
            arcpy.CopyRaster_management(layer_name, geotif, pixel_type="32_BIT_FLOAT", format="TIFF")
            if arcpy.Exists(layer_name):
                arcpy.Delete_management(layer_name)
            arcpy.DefineProjection_management(geotif, proj_in)

        # Mosaic
        tif_files_to_mosaic = [rasterio.open(fp) for fp in outTIF_list]
        mosaic_array, out_transform = merge(tif_files_to_mosaic)
        out_meta = tif_files_to_mosaic[0].meta.copy()
        out_meta.update({'driver': 'GTiff', 'count': 1,
                         'height': mosaic_array.shape[1],
                         'width': mosaic_array.shape[2],
                         'transform': out_transform})

        out_mosaic = os.path.join(out_files_mos, f"WUS_VIIRS_{yyyymmddd_str}_sinu_V1_{version}.tif")
        with rasterio.open(out_mosaic, 'w', **out_meta) as dest:
            dest.write(mosaic_array[0], 1)

        for tif in tif_files_to_mosaic:
            tif.close()

        # Project raster
        arcpy.env.snapRaster = snap_raster
        arcpy.env.extent = snap_raster
        arcpy.env.outputCoordinateSystem = snap_raster
        arcpy.env.cellSize = snap_raster

        projected_tif = os.path.join(out_projected, f"WUS_VIIRS_{yyyymmddd_str}_sinu_V1_geon83_{version}.tif")
        arcpy.ProjectRaster_management(out_mosaic, projected_tif, proj_out, "NEAREST", ".005")

        # Clip and mask
        clipped = ExtractByMask(projected_tif, extent, "INSIDE")
        clipped_path = os.path.join(out_projected, f"WUS_VIIRS_{yyyymmddd_str}_sinu_V1_geon83_GT100_{version}.tif")
        clipped.save(clipped_path)

        # fSCA > 100 masking
        final_fsca = Con(Raster(clipped_path) > 1, 1, Raster(clipped_path))
        final_fsca_100 = final_fsca * 100
        final_output = os.path.join(server, f"{yyyymmddd_str}_{version}.tif")
        final_fsca_100.save(final_output)
        print("fSCA file created")

        # Cleanup
        deletes = []
        for folder in [out_projected, out_files_mos, out_intermediary]:
            for file in os.listdir(folder):
                if not file.endswith(".tif"):
                    deletes.append(os.path.join(folder, file))
        for f in deletes:
            os.remove(f)

        # Move to next day
        start_date += timedelta(days=1)
    # delete intermediary directories
    # shutil.rmtree(out_intermediary)
    # shutil.rmtree(out_files_mos)
    # shutil.rmtree(out_projected)


########################################################################################################################

def fsca_processing_viirs(date: int, cfg: Config, version: str = "provisional"):
    # Set date range
    start_date = dt.strptime(str(date), "%Y%m%d")
    end_date = start_date

    # Generate list of dates
    date_list = pd.date_range(start_date, end_date, freq="D")

    if version in ["fsca_updated", "final"]:
        fsca_version = "final"
    else:
        fsca_version = "first"

    # Loop through tiles
    for tile in tile_list:
        input_nc = f"{netCDFs_og}/netcdf/{tile}/{tile}_WY2027_{fsca_version}.nc"
        # Open NetCDF once per tile
        with xr.open_dataset(input_nc) as ds:
            # Loop through dates
            for date in date_list:
                date_str = date.strftime("%Y%m%d")
                date_sel = date.strftime("%Y-%m-%d")
                year_str = date.strftime("%Y")

                # Create output directory
                output_folder = f"{netCDFs_og}/netcdf/{tile}/{date.year}"
                os.makedirs(output_folder, exist_ok=True)
                output_nc = f"{output_folder}/{tile}_WY2027_VIIRS_{date_str}_{fsca_version}.nc"

                if os.path.exists(output_nc):
                    print(f"Output file {output_nc} already exists, skipping.")
                    continue
                else:
                    # Subset to desired date
                    ds_subset = ds.sel(time=slice(date_sel, date_sel))
                    # Skip if date is not available
                    if ds_subset.sizes["time"] == 0:
                        print(f"Missing date: {tile} - {date_str}")
                        continue

                    # Save new NetCDF
                    ds_subset.to_netcdf(output_nc)

                    print(f"Saved: {tile} - {date_str}")

    print("Processing fSCA...")
    fsca_processing_tif_viirs(start_date, end_date, fsca_version, netCDF_WS, tile_list, output_fscaWS, proj_in, snap_raster,
                              extent, proj_out, cfg)

    print("Creating DMFSCA...")
    calculate_dmfsca(
        fSCA_folder="H:/WestUS_Data/Rittger_data/fsca_VIIRS/NRT_FSCA_WW_N83/",
        DMFSCA_folder="H:/WestUS_Data/Rittger_data/fsca_VIIRS/NRT_DMFSCA_WW_N83",
        fsca_version=fsca_version,
        wateryear_start=dt(2026, 10, 1),
        process_start_date=start_date,
        process_end_date=end_date
    )

    # Create mean layer
    print(f"Creating mean layer for {end_date.strftime('%Y%m%d')}...", end="")
    try:
        create_mean_layer(
            input_workspace=cfg.mean_layer_workspace,
            output_folder=cfg.mean_layer_output,
            dateList=[end_date.strftime('%m%d')],  # Date list is only the model run date when running daily
            start_year=cfg.mean_layer_start_year,
            end_year=cfg.mean_layer_end_year,
        )
        print(". \033[32mDone.\033[0m")
    except Exception as e:
        print(f"\n {e}")


if __name__ == "__main__":
    cfg = Config()
    start_date = dt(2026, 10, 1)
    end_date = dt(2026, 10, 1)
    # fsca_version="final"

    print("Processing fSCA...")
    from datetime import timedelta
    date = start_date
    while date <= end_date:
        fsca_processing_viirs(date=int(date.strftime("%Y%m%d")), cfg=cfg, version="fsca_updated")
        date += timedelta(days=1)
    # fsca_processing_tif_viirs(start_date, end_date, fsca_version, netCDF_WS, tile_list, output_fscaWS, proj_in, snap_raster,
    #                           extent, proj_out, cfg)

    # print("Calculating DMFSCA...")
    # calculate_dmfsca(
    #     fSCA_folder="H:/WestUS_Data/Rittger_data/fsca_VIIRS/NRT_FSCA_WW_N83/",
    #     DMFSCA_folder="H:/WestUS_Data/Rittger_data/fsca_VIIRS/NRT_DMFSCA_WW_N83",
    #     fsca_version=fsca_version,
    #     wateryear_start=dt(2026, 10, 1),
    #     process_start_date=start_date,
    #     process_end_date=end_date
    # )

    # Create mean layer
    # print(f"Creating mean layer for {end_date.strftime('%Y%m%d')}...", end="")
    # try:
    #     create_mean_layer(
    #         input_workspace=cfg.mean_layer_workspace,
    #         output_folder=cfg.mean_layer_output,
    #         dateList=[end_date.strftime('%m%d')],  # Date list is only the model run date when running daily
    #         start_year=cfg.mean_layer_start_year,
    #         end_year=cfg.mean_layer_end_year,
    #     )
    #     print(". \033[32mDone.\033[0m")
    # except Exception as e:
    #     print(f"\n {e}")