"""
TODO: Check in/out spatial extensions for arcpy: is this where the 999999's have been coming from?
"""
import os
import arcpy
from arcpy.sa import *
from datetime import datetime as dt
from datetime import timedelta
import rasterio
from SWE_Fusion_functions import merge
import time

# start_date = datetime(2026, 12, 3)
# end_date = datetime(2026, 12, 3)
year = "2026"
# fsca_version = "first"
##############
netCDF_WS = "H:/WestUS_Data/Rittger_data/fsca_VIIRS/NRT_NetCDFs/netcdf/"
tile_list = ['h08v04', 'h08v05', 'h09v04', 'h09v05', 'h10v04']
output_fscaWS = "H:/WestUS_Data/Rittger_data/fsca_VIIRS/NRT_FSCA_WW_N83/"
SinuModisProj = r"M:/SWE/WestWide/data/basemap/CoordinateSystems/Sinusodial_MODIS_custom_ET.prj"
snap_raster = "M:/SWE/WestWide/data/boundaries/SnapRaster_geon83.tif"
extent = rf"M:/SWE/WestWide/data/boundaries/Margulis_domain_geon83.shp"
projGEO = arcpy.SpatialReference(4269)
projALB = arcpy.SpatialReference(102039)
projSINU = arcpy.SpatialReference(SinuModisProj)
start_year = 2000
end_year =  2025
input_workspace = f"H:/WestUS_Data/Regress_SWE/HistoricalDaily_mask/"
output_folder = "W:/Spatial_SWE/WW_regression/mean_2000_2025_WY26_glacMask/"
outResults_SNM_Workspace ="J:/Spatial_SWE/SNM_regression/RT_report_data/"
outResults_WW_Workspace = "W:/Spatial_SWE/WW_regression/RT_report_data/"

#####
WW_band_zones = r"W:\data\hydro\20260113_BasinUpdatesNoSNM\WW_BasinBanded_noSNM_notahoe_albn83_sel_v2_updated.tif"
WW_watershed_zones = r"W:\data\hydro\20260113_BasinUpdatesNoSNM\WW_BasinBanded_noSNM_notahoe_albn83_sel_v2_updated.tif"
SNM_band_zones = "M:/SWE/WestWide/data/hydro/SNM/dwr_band_basins_geoSort_albn83_delin.tif"
SNM_watershed_zones = "M:/SWE/WestWide/data/hydro/SNM/dwr_basins_geoSort_albn83.tif"
case_field_wtrshd = "SrtName"
case_field_band = "SrtNmeBand"

#####
out_DSO_tif = f"{output_fscaWS}/{year}/DOS_outTifs/"


## function
def fsca_observation_analysis(start_date, end_date, netCDF_WS, tile_list, output_fscaWS, proj_in, snap_raster, extent, proj_out, model_version):
    """
        This code requires the user to download the NetCDF tiles from SnowToday and place them in the correct folder.
        TKTK This code should add a prompt that if the files are not in the correct folder, it will add a prompt. Ask Eric

        Once the folders are in the correct places, it will reprojects, mosiac, and process to a GeoTIFF for use in the
        CU Boulder LRM model. This will go from a Sinusodial MODIS projection to a GCS NAD83 projection. This function
        uses ArcPy and requires the proper license.

        Parameters:
            start_date (datetime object): e.g. datetime(2025, 5, 26)
            start_date (datetime object): e.g. datetime(2025, 5, 28)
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
        out_intermediary_DOS = os.path.join(server, "DSO_intermediary")
        out_files_mos_DOS = os.path.join(server, "DSO_outTifs")
        out_projected_DOS = os.path.join(server, "DSO_proj")

        os.makedirs(out_intermediary_DOS, exist_ok=True)
        os.makedirs(out_files_mos_DOS, exist_ok=True)
        os.makedirs(out_projected_DOS, exist_ok=True)

        ## processing data analysis
        out_DSO_tif = f"{output_fscaWS}/{year}/DSO_outTifs/WUS_Terra_{yyyymmddd_str}_sinu.v2025.1_daysSinceObs.tif"
        out_DSO_tif_proj = f"{output_fscaWS}/{year}/WUS_Terra_{yyyymmddd_str}_sinu.v2025.1_daysSinceObs_albn83.tif"
        SWEtable_WW = outResults_WW_Workspace + f"1_{model_version}/{yyyymmddd_str}_results/{yyyymmddd_str}swe_table_fSCA_DSO.dbf"
        SWEband_WW = outResults_WW_Workspace + f"1_{model_version}/{yyyymmddd_str}_results/{yyyymmddd_str}swe_band_table_fSCA_DSO.dbf"
        SWEtable_SNM = outResults_SNM_Workspace + f"1_{model_version}/{yyyymmddd_str}_results/{yyyymmddd_str}swe_table_fSCA_DSO.dbf"
        SWEband_SNM = outResults_SNM_Workspace + f"1_{model_version}/{yyyymmddd_str}_results/{yyyymmddd_str}swe_band_table_fSCA_DSO.dbf"

        # NetCDF and output paths
        netCDF_list = [os.path.join(netCDF_WS, tile, str(current_year),
                        f"SPIRES_NRT_{tile}_MOD09GA061_{yyyymmddd_str}_V2.0.nc")
                       for tile in tile_list]

        outTIF_list = [os.path.join(out_intermediary_DOS, f"{tile}_Terra_{yyyymmddd_str}.v2025.1.tif")
                       for tile in tile_list]

        if os.path.exists(os.path.join(out_projected_DOS, f"WUS_Terra_{yyyymmddd_str}_sinu.v2025.1_daysSinceObs_albn83.tif")):
            print(f"fSCA DSO for {yyyymmddd_str} exists")
            # Move to next day
            start_date += timedelta(days=1)
            continue
        else:
            # Convert NetCDF to GeoTIFF
            for netCDF, geotif in zip(netCDF_list, outTIF_list):
                print(f"Processing {netCDF}")
                layer_name = f"{geotif[:-4]}_layer"
                arcpy.MakeNetCDFRasterLayer_md(netCDF, "days_without_observation", "x", "y", layer_name, "", "", "BY_VALUE", "CENTER")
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

            out_mosaic = os.path.join(out_files_mos_DOS, f"WUS_Terra_{yyyymmddd_str}_sinu.v2025.1_daysSinceObs.tif")
            with rasterio.open(out_mosaic, 'w', **out_meta) as dest:
                dest.write(mosaic_array[0], 1)

            for tif in tif_files_to_mosaic:
                tif.close()

            # Project raster
            arcpy.env.snapRaster = snap_raster
            arcpy.env.extent = snap_raster
            arcpy.env.outputCoordinateSystem = snap_raster
            arcpy.env.cellSize = snap_raster

            projected_tif = f"H:/WestUS_Data/Rittger_data/fsca_v2025.0.1_ops/NRT_DSO_WW/{year}/WUS_Terra_{yyyymmddd_str}_sinu.v2025.1_daysSinceObs_albn83.tif"
            arcpy.ProjectRaster_management(out_mosaic, projected_tif, projALB, "NEAREST", "500 500")

            # Cleanup
            deletes = []
            for folder in [out_projected_DOS, out_files_mos_DOS, out_intermediary_DOS]:
                for file in os.listdir(folder):
                    if not file.endswith(".tif"):
                        deletes.append(os.path.join(folder, file))
            for f in deletes:
                os.remove(f)

            print("Processing for West Wide fSCA Analysis")
            ZonalStatisticsAsTable(WW_watershed_zones, case_field_wtrshd, projected_tif, SWEtable_WW, "DATA", "ALL")
            arcpy.conversion.ExportTable(SWEtable_WW, f"{SWEtable_WW[:-4]}.csv")
            ZonalStatisticsAsTable(WW_band_zones, case_field_band, projected_tif, SWEband_WW, "DATA", "ALL")
            arcpy.conversion.ExportTable(SWEband_WW, f"{SWEband_WW[:-4]}.csv")

            print("Processing for Sierra fSCA Analysis")
            ZonalStatisticsAsTable(SNM_watershed_zones, case_field_wtrshd, projected_tif, SWEtable_SNM, "DATA",
                                   "ALL")
            arcpy.conversion.ExportTable(SWEtable_SNM, f"{SWEtable_SNM[:-4]}.csv")
            ZonalStatisticsAsTable(SNM_band_zones, case_field_band, projected_tif, SWEband_SNM, "DATA", "ALL")
            arcpy.conversion.ExportTable(SWEband_SNM, f"{SWEband_SNM[:-4]}.csv")

            # Move to next day
            start_date += timedelta(days=1)

def fsca_observation_analysis_viirs(start_date, end_date, fsca_version, model_version, netCDF_WS, tile_list, output_fscaWS, proj_in, snap_raster, extent, proj_out):
    """
        This code requires the user to download the NetCDF tiles from SnowToday and place them in the correct folder.
        TKTK This code should add a prompt that if the files are not in the correct folder, it will add a prompt. Ask Eric

        Once the folders are in the correct places, it will reprojects, mosiac, and process to a GeoTIFF for use in the
        CU Boulder LRM model. This will go from a Sinusodial MODIS projection to a GCS NAD83 projection. This function
        uses ArcPy and requires the proper license.

        Parameters:
            start_date (datetime object): e.g. datetime(2025, 5, 26)
            start_date (datetime object): e.g. datetime(2025, 5, 28)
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
        out_intermediary_DOS = os.path.join(server, "DSO_intermediary")
        out_files_mos_DOS = os.path.join(server, "DSO_outTifs")
        out_projected_DOS = os.path.join(server, "DSO_proj")

        os.makedirs(out_intermediary_DOS, exist_ok=True)
        os.makedirs(out_files_mos_DOS, exist_ok=True)
        os.makedirs(out_projected_DOS, exist_ok=True)

        ## processing data analysis
        # out_DSO_tif = f"{output_fscaWS}/{year}/DSO_outTifs/WUS_Terra_{yyyymmddd_str}_sinu.v2025.1_daysSinceObs.tif"
        # out_DSO_tif_proj = f"{output_fscaWS}/{year}/WUS_Terra_{yyyymmddd_str}_sinu.v2025.1_daysSinceObs_albn83.tif"
        SWEtable_WW = outResults_WW_Workspace + f"1_{model_version}/{yyyymmddd_str}_results/{yyyymmddd_str}swe_table_fSCA_DSO_{fsca_version}.dbf"
        SWEband_WW = outResults_WW_Workspace + f"1_{model_version}/{yyyymmddd_str}_results/{yyyymmddd_str}swe_band_table_fSCA_DSO_{fsca_version}.dbf"
        SWEtable_SNM = outResults_SNM_Workspace + f"1_{model_version}/{yyyymmddd_str}_results/{yyyymmddd_str}swe_table_fSCA_DSO_{fsca_version}.dbf"
        SWEband_SNM = outResults_SNM_Workspace + f"1_{model_version}/{yyyymmddd_str}_results/{yyyymmddd_str}swe_band_table_fSCA_DSO_{fsca_version}.dbf"

        # NetCDF and output paths
        netCDF_list = [os.path.join(netCDF_WS, tile, str(current_year),
                                    f"{tile}_WY2027_VIIRS_{yyyymmddd_str}_{fsca_version}.nc")
                       for tile in tile_list]

        outTIF_list = [os.path.join(out_intermediary_DOS, f"{tile}_VIIRS_{yyyymmddd_str}_V1_{fsca_version}.tif")
                       for tile in tile_list]

        if os.path.exists(os.path.join(out_projected_DOS, f"WUS_VIIRS_{yyyymmddd_str}_daysSinceObs_albn83_{fsca_version}.tif")):
            print(f"fSCA DSO for {yyyymmddd_str} exists")
            # Move to next day
            start_date += timedelta(days=1)
            continue
        else:
            # Convert NetCDF to GeoTIFF
            for netCDF, geotif in zip(netCDF_list, outTIF_list):
                print(f"Processing {netCDF}")
                layer_name = f"{geotif[:-4]}_layer"
                arcpy.MakeNetCDFRasterLayer_md(netCDF, "days_since_observation_fsca", "x", "y", layer_name, "", "", "BY_VALUE", "CENTER")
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

            out_mosaic = os.path.join(out_files_mos_DOS, f"WUS_VIIRS_{yyyymmddd_str}_daysSinceObs_{fsca_version}.tif")
            with rasterio.open(out_mosaic, 'w', **out_meta) as dest:
                dest.write(mosaic_array[0], 1)

            for tif in tif_files_to_mosaic:
                tif.close()

            # Project raster
            arcpy.env.snapRaster = snap_raster
            arcpy.env.extent = snap_raster
            arcpy.env.outputCoordinateSystem = snap_raster
            arcpy.env.cellSize = snap_raster

            projected_tif = f"H:/WestUS_Data/Rittger_data/fsca_VIIRS/NRT_DSO_WW/{year}/WUS_VIIRS_{yyyymmddd_str}_daysSinceObs_albn83_{fsca_version}.tif"
            arcpy.ProjectRaster_management(out_mosaic, projected_tif, projALB, "NEAREST", "500 500")

            # Cleanup
            deletes = []
            for folder in [out_projected_DOS, out_files_mos_DOS, out_intermediary_DOS]:
                for file in os.listdir(folder):
                    if not file.endswith(".tif"):
                        deletes.append(os.path.join(folder, file))
            for f in deletes:
                os.remove(f)

            print("Processing for West Wide fSCA Analysis")
            ZonalStatisticsAsTable(WW_watershed_zones, case_field_wtrshd, projected_tif, SWEtable_WW, "DATA", "ALL")
            arcpy.conversion.ExportTable(SWEtable_WW, f"{SWEtable_WW[:-4]}.csv")
            ZonalStatisticsAsTable(WW_band_zones, case_field_band, projected_tif, SWEband_WW, "DATA", "ALL")
            arcpy.conversion.ExportTable(SWEband_WW, f"{SWEband_WW[:-4]}.csv")

            print("Processing for Sierra fSCA Analysis")
            ZonalStatisticsAsTable(SNM_watershed_zones, case_field_wtrshd, projected_tif, SWEtable_SNM, "DATA",
                                   "ALL")
            arcpy.conversion.ExportTable(SWEtable_SNM, f"{SWEtable_SNM[:-4]}.csv")
            ZonalStatisticsAsTable(SNM_band_zones, case_field_band, projected_tif, SWEband_SNM, "DATA", "ALL")
            arcpy.conversion.ExportTable(SWEband_SNM, f"{SWEband_SNM[:-4]}.csv")

            # Move to next day
            start_date += timedelta(days=1)

def fsca_obs_viirs(date: int, version: str = "provisional"):
    start_date = dt.strptime(str(date), "%Y%m%d")
    end_date = start_date
    print('Processing fSCA Data days since observation...')

    if version in ["fsca_updated", "final"]:
        fsca_version = "final"
    else:
        fsca_version = "first"

    fsca_observation_analysis_viirs(start_date=start_date, end_date=end_date, fsca_version=fsca_version, model_version=version, netCDF_WS=netCDF_WS, tile_list=tile_list,
                        output_fscaWS=output_fscaWS, proj_in=projSINU, snap_raster=snap_raster, extent=extent, proj_out=projGEO)

