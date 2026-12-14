"""
TODO: pass config variables rather than hardcoded rundate variables
"""
import shutil
import arcpy
import numpy as np
import os
import csv
from datetime import datetime as dt
from collections import defaultdict
import glob
import re
import pandas as pd

from run.utils import get_water_year
from run.snodas_processing import snodas_processing
from run.run_R_model import apply_domain_log
from config import Config

pd.options.mode.chained_assignment = None
# TURN OFF PROCESSING SO IT DOESN'T CRASH FOR NO REASON WHATSOEVER
arcpy.env.parallelProcessingFactor = "0"

######################################
# RUNDATE VARIABLES
######################################
# water_year = 2027
# rundate = "20261202"
# fsca_version = "first"
# WW_model_run = "RT_CanAdj_rcn_woCCR_nofscamskSens"
# SNM_model_run = "RT_CanAdj_rcn_woCCR_nofscamskSens"
aso_symbol = "§"
survey_date = "20260501"
## results workspaces
# SNM_results_workspace = "J:/Spatial_SWE/SNM_regression/RT_report_data/"
# WW_results_workspace = "W:/Spatial_SWE/WW_regression/RT_report_data/"

## reporting workspaces
# WW_reports_workspace = f"W:/documents/{water_year}_RT_Reports/"
# SNM_reports_workspace = f"J:/paperwork/0_UCSB_DWR_Project/{water_year}_RT_Reports/"

# WW_csv_path = rf"{WW_reports_workspace}/{rundate}_RT_report/{WW_model_run}/Tables/"
# WW_out_folder = rf"{WW_csv_path}/forUpload/"
# SNM_csv_path = rf"{SNM_reports_workspace}/{rundate}_RT_report/{SNM_model_run}/Tables/"
# SNM_out_folder = rf"{SNM_csv_path}/forUpload/"

table_domain_list = ["0PNW0", "INMT1", "INMT2", "NOCN0", "SOCN0"]

def clean_numeric(val):
    """Convert a value that might be a formatted string (with commas) back to float"""
    if isinstance(val, str):
        return float(val.replace(',', ''))
    return float(val)

def parse_sensors(s):
    # Handle NA or missing values
    if s is None or s == 'NA' or (isinstance(s, float) and np.isnan(s)):
        return np.nan, 0  # no sensors
    # match "4.7 ( 18 )"
    match = re.match(r'([\d\.]+)\s*\(\s*(\d+)\s*\)', s)
    if match:
        return float(match.group(1)), int(match.group(2))
    else:
        try:
            return float(s), 1
        except:
            return np.nan, 0

def WW_tables_for_report_provisional(rundate, modelRunName, averageRunName, results_workspace, reports_workspace, aso_bc_basins,
                         aso_symbol, survey_date=None, surveys_use=False, DSO=False, fsca_version="first"):

    # make dir if it doesn't already exists
    os.makedirs(reports_workspace + f"{modelRunName}", exist_ok=True)

    # dictionaries
    elevationBands = {
        "-1000": "< 0", "00000": "0-1,000'", "01000": "1,000-2,000'", "02000": "2,000-3,000'", "03000": "3,000-4,000'",
        "04000": "4,000-5,000'",
        "05000": "5,000-6,000'", "06000": "6,000-7,000'", "07000": "7,000-8,000'", "08000": "8,000-9,000'",
        "09000": "9,000-10,000'",
        "10000": "10,000-11,000'", "11000": "11,000-12,000'", "12000": "12,000-13,000'", "13000": "13,000-14,000'",
        "14000": "14,000-15,000'",
        "14000GT": ">14,000'", "13000GT": ">13,000'", "12000GT": ">12,000'", "11000GT": ">11,000'",
        "10000GT": ">10,000'", "09000GT": ">9,000'", "08000GT": ">8,000'",
        "07000GT": ">7,000'", "06000GT": ">6,000'", "05000GT": ">5,000'"}

    states = {"0PNW0": "Pacific Northwest", "INMT1": "Intermountain", "INMT2": "Intermountain",
              "SOCN0": "South Continental", "NOCN0": "North Continental"}
    bandTableIndex = {"0PNW0": "06", "INMT1": "09a", "INMT2": "09b", "SOCN0": "08", "NOCN0": "07"}
    wtshTableIndex = {"0PNW0": "01", "INMT1": "04a", "INMT2": "04b", "SOCN0": "03", "NOCN0": "02"}

    abbrevs = ["0PNW0", "INMT1", "INMT2", "NOCN0", "SOCN0"]
    domain_tab = {"0PNW0": "PNW", "INMT1": "INMT", "INMT2": "INMT", "NOCN0": "NOCN", "SOCN0": "SOCN"}

    # Add a helper function to append the symbol
    def add_special_symbol(basin_name, aso_bc_basins, aso_symbol):
        """Add symbol to basin name if it's in the special list"""
        if aso_bc_basins is None or len(aso_bc_basins) == 0:
            return basin_name
        if any(bc_basin in basin_name for bc_basin in aso_bc_basins):
            return f"{basin_name}{aso_symbol}"
        return basin_name

    ## set new date structure
    date_obj = dt.strptime(rundate, "%Y%m%d")
    formatted_date = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"

    date_abrev = f"{date_obj.month}/{date_obj.day}"

    if surveys_use:
        surv_date_obj = dt.strptime(survey_date, "%Y%m%d")
        surv_date_abrev = f"{surv_date_obj.month}/{surv_date_obj.day}"
        formatted_survey_date = f"{surv_date_obj.month}/{surv_date_obj.day}/{surv_date_obj.year}"

    # copy over files
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomBand_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomBand_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomHUC6_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomHUC6_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomRegion_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomRegion_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}band_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}band_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomBand_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomBand_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomHUC6_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomHUC6_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomRegion_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomRegion_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}band_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}band_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}Wtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}Wtshd_table.csv")
    shutil.copy(results_workspace + f"SNODAS/{rundate}_band_SNODAS_swe_table.csv",
                reports_workspace + f"{rundate}_band_SNODAS_swe_table.csv")
    shutil.copy(results_workspace + f"SNODAS/{rundate}_SNODAS_swe_table.csv",
                reports_workspace + f"{rundate}_SNODAS_swe_table.csv")
    shutil.copy(results_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv",
                reports_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv")
    shutil.copy(results_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv",
                reports_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv")

    if surveys_use:
        shutil.copy(results_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv",
                    reports_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv")
        shutil.copy(results_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv",
                    reports_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv")

    # make tables folder
    tables_workspace = reports_workspace + f"/{modelRunName}/Tables/"
    os.makedirs(tables_workspace, exist_ok=True)

    # open band table and sort
    df_band = pd.read_csv(reports_workspace + f"{modelRunName}/{rundate}band_table.csv")
    df_band['region'] = df_band["SrtNmeBand"].str[:5]
    df_band['VOL_AF'] = df_band['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
    df_band['AREA_MI2'] = df_band['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
    df_band['SWE_IN'] = df_band['SWE_IN'].round(1)
    df_band['Percent'] = df_band['Percent'].round(1)

    # open and sort the sensors table
    df_bnd_sens = pd.read_csv(reports_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv")
    df_bnd_sens = df_bnd_sens[["SrtNmeBand", "SWE_freq"]]
    df_bnd_sens = df_bnd_sens.rename(columns={"SWE_freq": "sensors"})

    # open and sort the banded percent of average table
    df_band_avg = pd.read_csv(reports_workspace + f"{averageRunName}/{rundate}anomBand_table.csv")
    df_band_avg = df_band_avg[["SrtNmeBand", "Average"]]
    df_band_avg = df_band_avg.rename(columns={"Average": "Avg"})

    # open and sort SNODAS code
    df_bnd_snodas = pd.read_csv(reports_workspace + f"{rundate}_band_SNODAS_swe_table.csv")
    df_bnd_snodas = df_bnd_snodas[["SrtNmeBand", "SWE_IN"]]
    df_bnd_snodas = df_bnd_snodas.rename(columns={"SWE_IN": "SNODAS"})

    ## merge DSO
    if DSO:
        df_bnd_dso = pd.read_csv(results_workspace + f"{rundate}swe_band_table_fSCA_DSO_{fsca_version}.csv")
        df_bnd_dso = df_bnd_dso[["SrtNmeBand", "MAX", "RANGE", "MEDIAN", "MEAN"]]
        df_bnd_dso["MEAN"] = df_bnd_dso["MEAN"].round(0)
        df_bnd_dso = df_bnd_dso.rename(columns={"MEAN": "Mean Days Since Obs.", "MAX": "Max Days Since Obs."})
        df_bnd_dso["Mean Days Since Obs."] = (
                date_obj - pd.to_timedelta(pd.to_numeric(df_bnd_dso["Mean Days Since Obs."],
                                                         errors="coerce").round(0), unit="D")).dt.strftime(
            "%m/%d/%Y").fillna("NA")
        df_bnd_dso = df_bnd_dso.rename(columns={
            "Mean Days Since Obs.": "Date of Last Satellite Observation"
        })

    # merge tables together
    merged_df = pd.merge(df_band, df_band_avg, on="SrtNmeBand", how="left")
    merged_df = pd.merge(merged_df, df_bnd_sens, on="SrtNmeBand", how="left")
    merged_df = pd.merge(merged_df, df_bnd_snodas, on="SrtNmeBand", how="left")

    if DSO:
        merged_df = pd.merge(merged_df, df_bnd_dso, on="SrtNmeBand", how="left")

    if surveys_use:
        df_bnd_surv = pd.read_csv(reports_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv")
        df_bnd_surv = df_bnd_surv[["SrtNmeBand", "SWE_freq"]]
        df_bnd_surv = df_bnd_surv.rename(columns={"SWE_freq": "surveys"})
        merged_df = pd.merge(merged_df, df_bnd_surv, on="SrtNmeBand", how="left")
        merged_df['surveys'] = merged_df['surveys'].fillna('NA')

    # merge to include NAs -- Check to see if this is done multiple times
    merged_df['Avg'] = merged_df['Avg'].fillna("NA")
    merged_df['Avg'] = merged_df['Avg'].apply(lambda x: int(round(x)) if x != "NA" else x)
    merged_df['sensors'] = merged_df['sensors'].fillna('NA')

    # separate into tables for domain
    for abbrev in abbrevs:
        state_df = merged_df[merged_df['region'] == abbrev]
        state_df['Basin_rw'] = state_df['SrtNmeBand'].apply(lambda x: x[9:-8] if x[-2:] == "GT" else x[9:-6])
        # state_df['Basin_rw'] = state_df['Basin_rw'].apply(lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        state_df['Num'] = state_df['SrtNmeBand'].str[6:8].astype(int).astype(str) + '.'
        state_df['Basin'] = state_df['Num'] + " " + state_df['Basin_rw']
        state_df['Elevation Band'] = state_df['SrtNmeBand'].str[-5:]
        state_df['Elevation Band'] = state_df['SrtNmeBand'].apply(lambda x: x[-7:] if x[-2:] == "GT" else x[-5:])
        state_df['Elevation Band'] = state_df['Elevation Band'].map(elevationBands)

        if abbrev == "SOCN0":
            bands = ["7,000-8,000'", "8,000-9,000'", "9,000-10,000'", "10,000-11,000'",
                     "11,000-12,000'", "12,000-13,000'", "13,000-14,000'"]
            rows = ['33. Animas', '21. San Juan']

            # loop through elevation bands
            for band in bands:
                subset = state_df.loc[state_df['Basin'].isin(rows) & state_df['Elevation Band'].isin([band])]

                # Get San Juan row for this band and its index
                san_juan_band_mask = (state_df['Basin'] == '21. San Juan') & (state_df['Elevation Band'] == band)

                if not san_juan_band_mask.any():
                    continue

                san_juan_index = state_df[san_juan_band_mask].index[0]

                subset['VOL_AF'] = subset['VOL_AF'].apply(clean_numeric)
                subset['AREA_MI2'] = subset['AREA_MI2'].apply(clean_numeric)
                subset['SWE_IN'] = pd.to_numeric(subset['SWE_IN'], errors='coerce')
                subset['Avg'] = pd.to_numeric(subset['Avg'], errors='coerce')
                subset['Percent'] = pd.to_numeric(subset['Percent'], errors='coerce')
                subset['SNODAS'] = pd.to_numeric(subset['SNODAS'], errors='coerce')

                # Summations
                sum_vals = subset[['VOL_AF', 'AREA_MI2']].sum()

                weights = subset['AREA_MI2']

                # SWE_IN
                valid_swe = subset['SWE_IN'].notna()
                swe_weighted = (subset.loc[valid_swe, 'SWE_IN'].mul(subset.loc[valid_swe, 'AREA_MI2']).sum() /
                                subset.loc[valid_swe, 'AREA_MI2'].sum()) if valid_swe.any() else np.nan

                # SNODAS
                valid_snodas = subset['SNODAS'].notna()
                snodas_weighted = (subset.loc[valid_snodas, 'SNODAS'].mul(subset.loc[valid_snodas, 'AREA_MI2']).sum() /
                                   subset.loc[valid_snodas, 'AREA_MI2'].sum()) if valid_snodas.any() else np.nan

                # Avg (percent of average)
                valid_avg = subset['Avg'].notna()
                pct_weighted = (subset.loc[valid_avg, 'Avg'].mul(subset.loc[valid_avg, 'AREA_MI2']).sum() /
                                subset.loc[valid_avg, 'AREA_MI2'].sum()) if valid_avg.any() else np.nan

                # Percent (SCA)
                valid_pct = subset['Percent'].notna()
                sca_weighted = (subset.loc[valid_pct, 'Percent'].mul(subset.loc[valid_pct, 'AREA_MI2']).sum() /
                                subset.loc[valid_pct, 'AREA_MI2'].sum()) if valid_pct.any() else np.nan

                subset[['SWE_from_sensors', 'Num_sensors']] = subset['sensors'].apply(
                    lambda x: pd.Series(parse_sensors(x)))

                # Weighted average SWE for sensors
                if subset['Num_sensors'].sum() > 0:
                    weighted_swe = (subset['SWE_from_sensors'] * subset['Num_sensors']).sum() / subset[
                        'Num_sensors'].sum()
                    total_sensors = subset['Num_sensors'].sum()
                    sensors_weighted_str = f"{weighted_swe:.1f} ( {total_sensors:.0f} )"
                else:
                    sensors_weighted_str = "NA"

                # Update the San Juan row IN PLACE with combined weighted values
                state_df.at[san_juan_index, 'Basin'] = '21. San Juan**'
                state_df.at[san_juan_index, 'VOL_AF'] = sum_vals['VOL_AF']
                state_df.at[san_juan_index, 'AREA_MI2'] = sum_vals['AREA_MI2']
                state_df.at[san_juan_index, 'SWE_IN'] = swe_weighted
                state_df.at[san_juan_index, 'Avg'] = pct_weighted
                state_df.at[san_juan_index, 'Avg'] = int(round(pct_weighted)) if pd.notna(pct_weighted) else np.nan
                state_df.at[san_juan_index, 'SNODAS'] = snodas_weighted
                state_df.at[san_juan_index, 'Percent'] = sca_weighted
                state_df.at[san_juan_index, 'sensors'] = sensors_weighted_str

                if surveys_use:
                    subset[['SWE_from_surveys', 'Num_surveys']] = subset['surveys'].apply(
                        lambda x: pd.Series(parse_sensors(x)))

                    # Weighted average SWE for sensors
                    if subset['Num_surveys'].sum() > 0:
                        weighted_swe = (subset['SWE_from_surveys'] * subset['Num_surveys']).sum() / subset[
                            'Num_surveys'].sum()
                        total_surveys = subset['Num_surveys'].sum()
                        surveys_weighted_str = f"{weighted_swe:.1f} ( {total_surveys:.0f} )"
                    else:
                        surveys_weighted_str = "NA"

                    state_df.at[san_juan_index, 'surveys'] = surveys_weighted_str


                # assert combined_row['AREA_MI2'] == subset['AREA_MI2'].sum()
        state_df['VOL_AF'] = state_df['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
        state_df['AREA_MI2'] = state_df['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
        state_df['sensors'] = state_df['sensors'].fillna('NA')
        state_df['VOL_AF'] = state_df['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
        state_df['AREA_MI2'] = state_df['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
        state_df['SWE_IN'] = state_df['SWE_IN'].round(1)
        state_df['Percent'] = state_df['Percent'].round(1)
        state_df['SNODAS'] = state_df['SNODAS'].round(1)

        # state_df['Avg'] = state_df['Avg'].apply(lambda x: int(round(x)) if x != "NA" else x)
        state_df['Avg'] = pd.to_numeric(state_df['Avg'], errors='coerce')

        # mask = state_df['Avg'] > 300
        #
        # state_df['Avg'] = state_df['Avg'].round().astype('Int64').astype(str)
        # state_df.loc[mask, 'Avg'] = '>300†'
        # state_df.loc[state_df['Avg'] == '<NA>', 'Avg'] = 'NA'

        # edit and export
        if not surveys_use:
            df_band_tbl = state_df[
                ['Basin', 'Elevation Band', "Avg", "SWE_IN", "Percent", "AREA_MI2", 'VOL_AF', "sensors", "SNODAS", "Date of Last Satellite Observation"]]

            # for export
            df_band_export = state_df[
                ['Basin', 'Elevation Band', "Avg", 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors",  "SNODAS", "Date of Last Satellite Observation"]]
            df_band_export = df_band_export.rename(
                columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                         "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "SNODAS": "SNODAS (in.)*"})
            top_header = ["", "", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                          formatted_date, formatted_date, formatted_date]
            df_band_export['Basin'] = df_band_export['Basin'].str.replace('Grande Ronde-Burnt-Powder_Imnaha',
                                                                          'Grande Ronde-Burnt-Powder-Imnaha',
                                                                          regex=False)
            df_band_export['Basin'] = df_band_export['Basin'].apply(
                lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
            df_band_export.columns = pd.MultiIndex.from_arrays(
                [top_header, df_band_export.columns]
            )
            df_band_export.to_csv(
                tables_workspace + f"{abbrev}_{rundate}_table{bandTableIndex[f'{abbrev}']}.csv", index=False, encoding='utf-8-sig')

        if surveys_use:
            df_band_tbl = state_df[
                ['Basin', 'Elevation Band', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "surveys",
                 "SNODAS", "Date of Last Satellite Observation"]]

            # for export
            df_band_export = state_df[
                ["Basin", 'Elevation Band', "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "surveys",
                 "SNODAS", "Date of Last Satellite Observation"]]
            df_band_export = df_band_export.rename(
                columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                         "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "surveys": "Surveys",
                         "SNODAS": "SNODAS (in.)*"})
            top_header = ["", "", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                          formatted_date, survey_date, formatted_date, formatted_date]
            df_band_export['Basin'] = df_band_export['Basin'].str.replace('Grande Ronde-Burnt-Powder_Imnaha',
                                                                          'Grande Ronde-Burnt-Powder-Imnaha',
                                                                          regex=False)
            df_band_export['Basin'] = df_band_export['Basin'].apply(
                lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
            df_band_export.columns = pd.MultiIndex.from_arrays(
                [top_header, df_band_export.columns]
            )
            df_band_export.to_csv(
                tables_workspace + f"{abbrev}_{rundate}_table{bandTableIndex[f'{abbrev}']}.csv", index=False, encoding='utf-8-sig')

        df_band_tbl.to_csv(tables_workspace + f"{abbrev}_{rundate}_table{bandTableIndex[f'{abbrev}']}_raw.csv",
                           index=False)

    ###
    print('Moving on to watershed table')
    # getting watershed table
    df_wtshd = pd.read_csv(reports_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv")
    df_wtshd['SWE_IN'] = df_wtshd['SWE_IN'].round(1)
    df_wtshd['Percent'] = df_wtshd['Percent'].round(1)
    df_wtshd['region'] = df_wtshd["SrtName"].str[:5]

    # get and sort the sensors table
    df_wtshd_sens = pd.read_csv(reports_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv")
    df_wtshd_sens = df_wtshd_sens[["SrtName", "SWE_freq"]]
    df_wtshd_sens = df_wtshd_sens.rename(columns={"SWE_freq": "sensors"})

    # get and sort the percent of average table
    df_wtshd_avg = pd.read_csv(reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    df_wtshd_avg = df_wtshd_avg[["SrtName", "Average"]]
    df_wtshd_avg = df_wtshd_avg.rename(columns={"Average": "Avg"})

    # open and sort SNODAS code
    df_wtshd_snodas = pd.read_csv(reports_workspace + f"{rundate}_SNODAS_swe_table.csv")
    df_wtshd_snodas = df_wtshd_snodas[["SrtName", "SWE_IN"]]
    df_wtshd_snodas = df_wtshd_snodas.rename(columns={"SWE_IN": "SNODAS"})

    if DSO:
        df_wtsh_dso = pd.read_csv(results_workspace + f"{rundate}swe_table_fSCA_DSO_{fsca_version}.csv")
        df_wtsh_dso = df_wtsh_dso[["SrtName", "MAX", "RANGE", "MEDIAN", "MEAN"]]
        df_wtsh_dso["MEAN"] = df_wtsh_dso["MEAN"].round(0)
        df_wtsh_dso = df_wtsh_dso.rename(columns={"MEAN": "Mean Days Since Obs.", "MAX": "Max Days Since Obs."})
        df_wtsh_dso["Mean Days Since Obs."] = (
                date_obj - pd.to_timedelta(pd.to_numeric(df_wtsh_dso["Mean Days Since Obs."],
                                                         errors="coerce").round(0), unit="D")).dt.strftime(
            "%m/%d/%Y").fillna("NA")
        df_wtsh_dso = df_wtsh_dso.rename(columns={
            "Mean Days Since Obs.": "Date of Last Satellite Observation"
        })

    # merge tables together
    merged_wtshd_df = pd.merge(df_wtshd, df_wtshd_avg, on="SrtName", how="left")
    merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_sens, on="SrtName", how="left")
    merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_snodas, on="SrtName", how="left")
    if DSO:
        merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtsh_dso, on="SrtName", how="left")

    if surveys_use:
        df_wtshd_surv = pd.read_csv(reports_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv")
        df_wtshd_surv = df_wtshd_surv[["SrtName", "SWE_freq"]]
        df_wtshd_surv = df_wtshd_surv.rename(columns={"SWE_freq": "surveys"})
        merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_surv, on="SrtName", how="left")
        merged_wtshd_df['surveys'] = merged_wtshd_df['surveys'].fillna('NA')

    # merge to include NAs -- Check to see if this is done multiple times
    merged_wtshd_df['Avg'] = merged_wtshd_df['Avg'].fillna("NA")
    merged_wtshd_df['Avg'] = merged_wtshd_df['Avg'].apply(lambda x: int(round(x)) if x != "NA" else x)
    merged_wtshd_df['sensors'] = merged_wtshd_df['sensors'].fillna('NA')

    # separate into tables for domain
    for abbrev in abbrevs:
        state_wtshd_df = merged_wtshd_df[merged_wtshd_df['region'] == abbrev]
        state_wtshd_df['Basin_rw'] = state_wtshd_df['SrtName'].str[9:]
        # state_wtshd_df['Basin_rw'] = state_wtshd_df['Basin_rw'].apply(lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        state_wtshd_df['Num'] = state_wtshd_df['SrtName'].str[6:8].astype(int).astype(str) + '.'
        state_wtshd_df['Basin'] = state_wtshd_df['Num'] + " " + state_wtshd_df['Basin_rw']

        if abbrev == "SOCN0":
            for c in ['VOL_AF', 'AREA_MI2']:
                state_wtshd_df[c] = (
                    state_wtshd_df[c]
                    .astype(str)
                    .str.replace(',', '', regex=False)
                    .astype(float)
                )

            rows = ['33. Animas', '21. San Juan']
            subset = state_wtshd_df.loc[state_wtshd_df['Basin'].isin(rows)]

            # Get San Juan row and its index
            san_juan_mask = state_wtshd_df['Basin'] == '21. San Juan'
            san_juan_index = state_wtshd_df[san_juan_mask].index[0]

            # Summations
            sum_vals = subset[['VOL_AF', 'AREA_MI2']].sum()

            weights = subset['AREA_MI2']

            # SWE_IN
            valid_swe = subset['SWE_IN'].notna()
            swe_weighted = (subset.loc[valid_swe, 'SWE_IN'].mul(subset.loc[valid_swe, 'AREA_MI2']).sum() /
                            subset.loc[valid_swe, 'AREA_MI2'].sum()) if valid_swe.any() else np.nan

            # SNODAS
            valid_snodas = subset['SNODAS'].notna()
            snodas_weighted = (subset.loc[valid_snodas, 'SNODAS'].mul(subset.loc[valid_snodas, 'AREA_MI2']).sum() /
                               subset.loc[valid_snodas, 'AREA_MI2'].sum()) if valid_snodas.any() else np.nan

            # Avg (percent of average)
            valid_avg = subset['Avg'].notna()
            pct_weighted = (subset.loc[valid_avg, 'Avg'].mul(subset.loc[valid_avg, 'AREA_MI2']).sum() /
                            subset.loc[valid_avg, 'AREA_MI2'].sum()) if valid_avg.any() else np.nan

            # Percent (SCA)
            valid_pct = subset['Percent'].notna()
            sca_weighted = (subset.loc[valid_pct, 'Percent'].mul(subset.loc[valid_pct, 'AREA_MI2']).sum() /
                            subset.loc[valid_pct, 'AREA_MI2'].sum()) if valid_pct.any() else np.nan

            subset[['SWE_from_sensors', 'Num_sensors']] = subset['sensors'].apply(
                lambda x: pd.Series(parse_sensors(x)))

            # Weighted average SWE for sensors
            if subset['Num_sensors'].sum() > 0:
                weighted_swe = (subset['SWE_from_sensors'] * subset['Num_sensors']).sum() / subset['Num_sensors'].sum()
                total_sensors = subset['Num_sensors'].sum()
                sensors_weighted_str = f"{weighted_swe:.1f} ( {total_sensors:.0f} )"
            else:
                sensors_weighted_str = "NA"

            # Update the San Juan row IN PLACE with combined weighted values
            state_wtshd_df.at[san_juan_index, 'Basin'] = '21. San Juan**'
            state_wtshd_df.at[san_juan_index, 'VOL_AF'] = sum_vals['VOL_AF']
            state_wtshd_df.at[san_juan_index, 'AREA_MI2'] = sum_vals['AREA_MI2']
            state_wtshd_df.at[san_juan_index, 'SWE_IN'] = swe_weighted
            state_wtshd_df.at[san_juan_index, 'Avg'] = pct_weighted
            state_wtshd_df.at[san_juan_index, 'Avg'] = int(round(pct_weighted)) if pd.notna(pct_weighted) else np.nan
            state_wtshd_df.at[san_juan_index, 'SNODAS'] = snodas_weighted
            state_wtshd_df.at[san_juan_index, 'Percent'] = sca_weighted
            state_wtshd_df.at[san_juan_index, 'sensors'] = sensors_weighted_str

            if surveys_use:
                subset[['SWE_from_surveys', 'Num_surveys']] = subset['surveys'].apply(
                    lambda x: pd.Series(parse_sensors(x)))

                # Weighted average SWE for sensors
                if subset['Num_surveys'].sum() > 0:
                    weighted_swe = (subset['SWE_from_surveys'] * subset['Num_surveys']).sum() / subset[
                        'Num_surveys'].sum()
                    total_surveys = subset['Num_surveys'].sum()
                    surveys_weighted_str = f"{weighted_swe:.1f} ( {total_surveys:.0f} )"
                else:
                    surveys_weighted_str = "NA"

                state_wtshd_df.at[san_juan_index, 'surveys'] = surveys_weighted_str

        state_wtshd_df['VOL_AF'] = state_wtshd_df['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
        state_wtshd_df['AREA_MI2'] = state_wtshd_df['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
        state_wtshd_df['SWE_IN'] = state_wtshd_df['SWE_IN'].round(1)
        state_wtshd_df['Percent'] = state_wtshd_df['Percent'].round(1)
        state_wtshd_df['Avg'] = state_wtshd_df['Avg'].fillna("NA")
        state_wtshd_df['SNODAS'] = state_wtshd_df['SNODAS'].round(1)

        # state_wtshd_df.loc[state_wtshd_df['Avg'] > 300, 'Avg'] = 300
        # state_wtshd_df['Avg'] = state_wtshd_df['Avg'].astype(str)
        # state_wtshd_df.loc[state_wtshd_df['Avg'] == '300', 'Avg'] = '300†'
        # state_wtshd_df.loc[state_wtshd_df['Avg'] == '<NA>', 'Avg'] = 'NA'

        if not surveys_use:
            df_wtshd_tbl = state_wtshd_df[
                ['Basin', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "SNODAS", "Date of Last Satellite Observation"]]

            # for export
            df_wtshd_export = state_wtshd_df[
                ["Basin", "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "SNODAS", "Date of Last Satellite Observation"]]
            df_wtshd_export = df_wtshd_export.rename(
                columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                         "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "SNODAS": "SNODAS (in.)*"})
            top_header = ["", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                          formatted_date, formatted_date, formatted_date]
            df_wtshd_export['Basin'] = df_wtshd_export['Basin'].str.replace('Grande Ronde-Burnt-Powder_Imnaha',
                                                                            'Grande Ronde-Burnt-Powder-Imnaha',
                                                                            regex=False)
            df_wtshd_export['Basin'] = df_wtshd_export['Basin'].apply(
                lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
            df_wtshd_export.columns = pd.MultiIndex.from_arrays(
                [top_header, df_wtshd_export.columns]
            )
            df_wtshd_export.to_csv(
                tables_workspace + f"{abbrev}_{rundate}_table{wtshTableIndex[f'{abbrev}']}.csv", index=False, encoding='utf-8-sig')



        if surveys_use:
            df_wtshd_tbl = state_wtshd_df[
                ['Basin', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "surveys", "SNODAS", "Date of Last Satellite Observation"]]

            # for export
            df_wtshd_export = state_wtshd_df[
                ["Basin", "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "surveys", "SNODAS", "Date of Last Satellite Observation"]]
            df_wtshd_export = df_wtshd_export.rename(
                columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                         "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "SNODAS": "SNODAS (in.)*"})
            top_header = ["", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                          formatted_date, survey_date, formatted_date,formatted_date]
            df_wtshd_export['Basin'] = df_wtshd_export['Basin'].str.replace('Grande Ronde-Burnt-Powder_Imnaha',
                                                                            'Grande Ronde-Burnt-Powder-Imnaha',
                                                                            regex=False)
            df_wtshd_export['Basin'] = df_wtshd_export['Basin'].apply(
                lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
            df_wtshd_export.columns = pd.MultiIndex.from_arrays(
                [top_header, df_wtshd_export.columns]
            )
            df_wtshd_export.to_csv(
                tables_workspace + f"{abbrev}_{rundate}_table{wtshTableIndex[f'{abbrev}']}.csv", index=False, encoding='utf-8-sig')

        df_wtshd_tbl.to_csv(tables_workspace + f"{abbrev}_{rundate}_table{wtshTableIndex[f'{abbrev}']}_raw.csv", index=False)

def SNM_tables_for_report_provisional(rundate, modelRunName, averageRunName, results_workspace, reports_workspace,
                          aso_bc_basins, aso_symbol,survey_date=None,surveys_use=False, DSO=False, fsca_version="first"):
    os.makedirs(reports_workspace + f"{modelRunName}", exist_ok=True)
    # dictionaries
    elevationBands = {
        "-1000": "< 0", "00000": "0", "01000": "1,000-2,000'", "02000": "2,000-3,000'", "03000": "3,000-4,000'",
        "04000": "4,000-5,000'",
        "05000": "5,000-6,000'", "06000": "6,000-7,000'", "07000": "7,000-8,000'", "08000": "8,000-9,000'",
        "09000": "9,000-10,000'",
        "10000": "10,000-11,000'", "11000": "11,000-12,000'", "12000": "12,000-13,000'", "13000": "13,000-14,000'",
        "14000": "14,000-15,000'",
        "14000GT": ">14,000'", "13000GT": ">13,000'", "12000GT": ">12,000'", "11000GT": ">11,000'",
        "10000GT": ">10,000'", "09000GT": ">9,000'", "08000GT": ">8,000'",
        "07000GT": ">7,000'", "06000GT": ">6,000'", "05000GT": ">5,000'"}

    # Add a helper function to append the symbol
    def add_special_symbol(basin_name, aso_bc_basins, aso_symbol):
        """Add symbol to basin name if it's in the special list"""
        if aso_bc_basins is None or len(aso_bc_basins) == 0:
            return basin_name
        if any(bc_basin in basin_name for bc_basin in aso_bc_basins):
            return f"{basin_name}{aso_symbol}"
        return basin_name

    ## set new date structure
    date_obj = dt.strptime(rundate, "%Y%m%d")
    formatted_date = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"
    date_abrev = f"{date_obj.month}/{date_obj.day}"

    if surveys_use:
        surv_date_obj = dt.strptime(survey_date, "%Y%m%d")
        surv_date_abrev = f"{surv_date_obj.month}/{surv_date_obj.day}"
        formatted_survey_date = f"{surv_date_obj.month}/{surv_date_obj.day}/{surv_date_obj.year}"

    # copy over files
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomBand_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomBand_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}band_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}band_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomBand_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomBand_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}band_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}band_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}Wtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}Wtshd_table.csv")
    shutil.copy(results_workspace + f"SNODAS/{rundate}_band_SNODAS_swe_table.csv",
                reports_workspace + f"{rundate}_band_SNODAS_swe_table.csv")
    shutil.copy(results_workspace + f"SNODAS/{rundate}_SNODAS_swe_table.csv",
                reports_workspace + f"{rundate}_SNODAS_swe_table.csv")
    shutil.copy(results_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv",
                reports_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv")
    shutil.copy(results_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv",
                reports_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv")

    if surveys_use:
        shutil.copy(results_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv",
                    reports_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv")
        shutil.copy(results_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv",
                    reports_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv")

    # make tables folder
    tables_workspace = reports_workspace + f"/{modelRunName}/Tables/"
    os.makedirs(tables_workspace, exist_ok=True)

    # open band table and sort
    df_band = pd.read_csv(reports_workspace + f"{modelRunName}/{rundate}band_table.csv")
    df_band['VOL_AF'] = df_band['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
    df_band['AREA_MI2'] = df_band['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
    df_band['SWE_IN'] = df_band['SWE_IN'].round(1)
    df_band['Percent'] = df_band['Percent'].round(1)

    # open and sort the sensors table
    df_bnd_sens = pd.read_csv(reports_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv")
    df_bnd_sens = df_bnd_sens[["SrtNmeBand", "SWE_freq"]]
    df_bnd_sens = df_bnd_sens.rename(columns={"SWE_freq": "sensors"})

    # open and sort the banded percent of average table
    df_band_avg = pd.read_csv(reports_workspace + f"{averageRunName}/{rundate}anomBand_table.csv")
    df_band_avg = df_band_avg[["SrtNmeBand", "Average"]]
    df_band_avg = df_band_avg.rename(columns={"Average": "Avg"})

    # open and sort SNODAS code
    df_bnd_snodas = pd.read_csv(reports_workspace + f"{rundate}_band_SNODAS_swe_table.csv")
    df_bnd_snodas = df_bnd_snodas[["SrtNmeBand", "SWE_IN"]]
    df_bnd_snodas = df_bnd_snodas.rename(columns={"SWE_IN": "SNODAS"})
    df_bnd_snodas['SNODAS'] = df_bnd_snodas['SNODAS'].round(1)

    if DSO:
        df_band_dso = pd.read_csv(results_workspace + f"{rundate}swe_band_table_fSCA_DSO_{fsca_version}.csv")
        df_band_dso = df_band_dso[["SrtNmeBand", "MAX", "RANGE", "MEDIAN", "MEAN"]]
        df_band_dso['MEAN'] = df_band_dso['MEAN'].round(0)
        df_band_dso = df_band_dso.rename(columns={"MEAN": "Mean Days Since Obs.", "MAX": "Max Days Since Obs."})
        df_band_dso["Mean Days Since Obs."] = (date_obj - pd.to_timedelta(pd.to_numeric(df_band_dso["Mean Days Since Obs."],
                                                                                        errors="coerce").round(0),unit="D")).dt.strftime("%m/%d/%Y").fillna("NA")
        df_band_dso = df_band_dso.rename(columns={
            "Mean Days Since Obs.": "Date of Last Satellite Observation"
        })

    # merge tables together
    merged_df = pd.merge(df_band, df_band_avg, on="SrtNmeBand", how="left")
    merged_df = pd.merge(merged_df, df_bnd_sens, on="SrtNmeBand", how="left")
    merged_df = pd.merge(merged_df, df_bnd_snodas, on="SrtNmeBand", how="left")

    if DSO:
        merged_df = pd.merge(merged_df, df_band_dso, on="SrtNmeBand", how="left")

    if surveys_use:
        df_bnd_surv = pd.read_csv(reports_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv")
        df_bnd_surv = df_bnd_surv[["SrtNmeBand", "SWE_freq"]]
        df_bnd_surv = df_bnd_surv.rename(columns={"SWE_freq": "surveys"})
        merged_df = pd.merge(merged_df, df_bnd_surv, on="SrtNmeBand", how="left")
        merged_df['surveys'] = merged_df['surveys'].fillna('NA')

    # merge to include NAs -- Check to see if this is done multiple times
    merged_df['Avg'] = pd.to_numeric(merged_df['Avg'], errors='coerce')
    merged_df['Avg'] = merged_df['Avg'].apply(lambda x: int(round(x)) if pd.notna(x) else x)
    merged_df['sensors'] = merged_df['sensors'].fillna('NA')

    # merged_df.loc[merged_df['Avg'] > 300, 'Avg'] = 300
    # merged_df['Avg'] = merged_df['Avg'].astype(str)
    # merged_df.loc[merged_df['Avg'] == '300', 'Avg'] = '300†'
    # merged_df.loc[merged_df['Avg'] == 'nan', 'Avg'] = 'NA'

    # separate into tables for domain
    merged_df['Basin_rw'] = merged_df['SrtNmeBand'].apply(lambda x: x[2:-7] if x[-2:] == "GT" else x[2:-5])
    # merged_df['Basin_rw'] = merged_df['Basin_rw'].apply(lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
    merged_df['Num'] = merged_df['SrtNmeBand'].str[:2].astype(int).astype(str) + '.'
    merged_df['Basin'] = merged_df['Num'] + " " + merged_df['Basin_rw']
    merged_df['Elevation Band'] = merged_df['SrtNmeBand'].apply(lambda x: x[-7:] if x[-2:] == "GT" else x[-5:])
    merged_df['Elevation Band'] = merged_df['Elevation Band'].map(elevationBands)

    # edit and export
    if not surveys_use:
        df_band_tbl = merged_df[
            ['Basin', 'Elevation Band', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "SNODAS", "Date of Last Satellite Observation"]]

        # for export
        df_band_export = merged_df[
            ["Basin", 'Elevation Band', "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "SNODAS", "Date of Last Satellite Observation"]]
        df_band_export = df_band_export.rename(
            columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                     "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "SNODAS": "SNODAS (in.)*"})
        top_header = ["", "", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                      formatted_date, formatted_date, formatted_date]
        df_band_export['Basin'] = df_band_export['Basin'].str.replace('Tuolomne', 'Tuolumne', regex=False)
        df_band_export['Basin'] = df_band_export['Basin'].apply(
            lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        df_band_export.columns = pd.MultiIndex.from_arrays(
            [top_header, df_band_export.columns]
        )
        df_band_export.to_csv(
            tables_workspace + f"SNM_{rundate}_table10.csv", index=False, encoding='utf-8-sig')

    if surveys_use:
        df_band_tbl = merged_df[
            ['Basin', 'Elevation Band', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "surveys",
             "SNODAS", "Mean Days Since SCA Obs."]]

        # for export
        df_band_export = merged_df[
            ["Basin", 'Elevation Band', "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "surveys",
             "SNODAS", "Mean Days Since SCA Obs."]]
        df_band_export = df_band_export.rename(
            columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                     "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "surveys": "Surveys",
                     "SNODAS": "SNODAS (in.)*"})
        top_header = ["", "", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                      formatted_date, formatted_survey_date, formatted_date, formatted_date, formatted_date]
        df_band_export['Basin'] = df_band_export['Basin'].str.replace('Tuolomne', 'Tuolumne', regex=False)
        df_band_export['Basin'] = df_band_export['Basin'].apply(
            lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        df_band_export.columns = pd.MultiIndex.from_arrays(
            [top_header, df_band_export.columns]
        )
        df_band_export.to_csv(
            tables_workspace + f"SNM_{rundate}_table10.csv", index=False, encoding='utf-8-sig')

        # check for standard deviation values
        swe_exceeded = pd.to_numeric(df_band_tbl['SWE_IN'], errors='coerce')
        avg_exceeded = pd.to_numeric(df_band_tbl['Avg'], errors='coerce')
        swe_threshold = swe_exceeded.max() + 2 * swe_exceeded.std()
        avg_threshold = avg_exceeded.max() + 2 * avg_exceeded.std()
        swe_exceeds = df_band_tbl.loc[swe_exceeded > swe_threshold]
        avg_exceeds = df_band_tbl.loc[avg_exceeded > avg_threshold]
        print("SWE rows exceeding threshold:")
        print(swe_exceeds)

        df_band_tbl.to_csv(tables_workspace + f"SNM_{rundate}_table10_raw.csv",
                           index=False)

    ###
    print('Moving on to watershed table')
    # getting watershed table
    df_wtshd = pd.read_csv(reports_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv")
    df_wtshd['VOL_AF'] = df_wtshd['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
    df_wtshd['AREA_MI2'] = df_wtshd['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
    df_wtshd['SWE_IN'] = df_wtshd['SWE_IN'].round(1)
    df_wtshd['Percent'] = df_wtshd['Percent'].round(1)
    df_wtshd['region'] = df_wtshd["SrtName"].str[:5]

    # get and sort the sensors table
    df_wtshd_sens = pd.read_csv(reports_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv")
    df_wtshd_sens = df_wtshd_sens[["SrtName", "SWE_freq"]]
    df_wtshd_sens = df_wtshd_sens.rename(columns={"SWE_freq": "sensors"})

    # get and sort the percent of average table
    df_wtshd_avg = pd.read_csv(reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    df_wtshd_avg = df_wtshd_avg[["SrtName", "Average"]]
    df_wtshd_avg = df_wtshd_avg.rename(columns={"Average": "Avg"})

    # open and sort SNODAS code
    df_wtshd_snodas = pd.read_csv(reports_workspace + f"{rundate}_SNODAS_swe_table.csv")
    df_wtshd_snodas = df_wtshd_snodas[["SrtName", "SWE_IN"]]
    df_wtshd_snodas = df_wtshd_snodas.rename(columns={"SWE_IN": "SNODAS"})
    df_wtshd_snodas['SNODAS'] = df_wtshd_snodas['SNODAS'].round(1)

    if DSO:
        df_wtshd_dso = pd.read_csv(results_workspace + f"{rundate}swe_table_fSCA_DSO_{fsca_version}.csv")
        df_wtshd_dso = df_wtshd_dso[["SrtName", "MAX", "RANGE", "MEDIAN", "MEAN"]]
        df_wtshd_dso["MEAN"] = df_wtshd_dso["MEAN"].round(0)
        df_wtshd_dso = df_wtshd_dso.rename(columns={"MEAN": "Mean Days Since Obs.", "MAX": "Max Days Since Obs."})
        df_wtshd_dso["Mean Days Since Obs."] = (
                    date_obj - pd.to_timedelta(pd.to_numeric(df_wtshd_dso["Mean Days Since Obs."],
                                                             errors="coerce").round(0), unit="D")).dt.strftime(
            "%m/%d/%Y").fillna("NA")
        df_wtshd_dso = df_wtshd_dso.rename(columns={
            "Mean Days Since Obs.": "Date of Last Satellite Observation"
        })

    # merge tables together
    merged_wtshd_df = pd.merge(df_wtshd, df_wtshd_avg, on="SrtName", how="left")
    merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_sens, on="SrtName", how="left")
    merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_snodas, on="SrtName", how="left")

    if DSO:
        merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_dso, on="SrtName", how="left")

    if surveys_use:
        df_wtshd_surv = pd.read_csv(reports_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv")
        df_wtshd_surv = df_wtshd_surv[["SrtName", "SWE_freq"]]
        df_wtshd_surv = df_wtshd_surv.rename(columns={"SWE_freq": "surveys"})
        merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_surv, on="SrtName", how="left")
        merged_wtshd_df['surveys'] = merged_wtshd_df['surveys'].fillna('NA')

    # merge to include NAs -- Check to see if this is done multiple times
    merged_wtshd_df['sensors'] = merged_wtshd_df['sensors'].fillna('NA')

    merged_wtshd_df['Avg'] = pd.to_numeric(merged_wtshd_df['Avg'], errors='coerce')
    merged_wtshd_df['Avg'] = merged_wtshd_df['Avg'].apply(lambda x: int(round(x)) if pd.notna(x) else x)
    # merged_wtshd_df.loc[merged_wtshd_df['Avg'] > 300, 'Avg'] = 300
    # merged_wtshd_df['Avg'] = merged_wtshd_df['Avg'].astype(str)
    # merged_wtshd_df.loc[merged_wtshd_df['Avg'] == '300', 'Avg'] = '300†'
    # merged_wtshd_df.loc[merged_wtshd_df['Avg'] == '<NA>', 'Avg'] = 'NA'

    # separate into tables for domain
    merged_wtshd_df['Basin_rw'] = merged_wtshd_df['SrtName'].str[2:]
    # merged_wtshd_df['Basin_rw'] = merged_wtshd_df['Basin_rw'].apply(
        # lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
    merged_wtshd_df['Num'] = merged_wtshd_df['SrtName'].str[:2].astype(int).astype(str) + '.'
    merged_wtshd_df['Basin'] = merged_wtshd_df['Num'] + " " + merged_wtshd_df['Basin_rw']

    # edit and export
    if not surveys_use:
        df_wtshd_tbl = merged_wtshd_df[
            ['Basin', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "SNODAS", "Date of Last Satellite Observation"]]

        # for export
        df_wtshd_export = merged_wtshd_df[
            ["Basin", "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "SNODAS", "Date of Last Satellite Observation"]]
        df_wtshd_export = df_wtshd_export.rename(
            columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                     "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "SNODAS": "SNODAS (in.)*"})
        top_header = ["", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                      formatted_date, formatted_date, formatted_date]
        df_wtshd_export['Basin'] = df_wtshd_export['Basin'].str.replace('Tuolomne', 'Tuolumne', regex=False)
        df_wtshd_export['Basin'] = df_wtshd_export['Basin'].apply(
            lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        df_wtshd_export.columns = pd.MultiIndex.from_arrays(
            [top_header, df_wtshd_export.columns]
        )
        df_wtshd_export.to_csv(
            tables_workspace + f"SNM_{rundate}_table05.csv", index=False, encoding='utf-8-sig')

    if surveys_use:
        df_wtshd_tbl = merged_wtshd_df[
            ['Basin', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "surveys", "SNODAS", "Date of Last Satellite Observation"]]

        # for export
        df_wtshd_export = merged_wtshd_df[
            ["Basin", "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "surveys", "SNODAS", "Date of Last Satellite Observation"]]
        df_wtshd_export = df_wtshd_export.rename(
            columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                     "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "surveys":"Surveys","SNODAS": "SNODAS (in.)"})
        top_header = ["", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                      formatted_date, formatted_survey_date, formatted_date, formatted_date, formatted_date]
        df_wtshd_export['Basin'] = df_wtshd_export['Basin'].str.replace('Tuolomne', 'Tuolumne', regex=False)
        df_wtshd_export['Basin'] = df_wtshd_export['Basin'].apply(
            lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        df_wtshd_export.columns = pd.MultiIndex.from_arrays(
            [top_header, df_wtshd_export.columns]
        )
        df_wtshd_export.to_csv(
                tables_workspace + f"SNM_{rundate}_table05.csv", index=False, encoding='utf-8-sig')

    df_wtshd_tbl.to_csv(tables_workspace + f"SNM_{rundate}_table05_raw.csv",
                        index=False)

def WW_tables_for_report_final(rundate, modelRunName, averageRunName, results_workspace, reports_workspace, aso_bc_basins,
                         aso_symbol, survey_date=None, surveys_use=False, DSO=False, fsca_version="final"):

    # make dir if it doesn't already exists
    os.makedirs(reports_workspace + f"{modelRunName}", exist_ok=True)

    # dictionaries
    elevationBands = {
        "-1000": "< 0", "00000": "0-1,000'", "01000": "1,000-2,000'", "02000": "2,000-3,000'", "03000": "3,000-4,000'",
        "04000": "4,000-5,000'",
        "05000": "5,000-6,000'", "06000": "6,000-7,000'", "07000": "7,000-8,000'", "08000": "8,000-9,000'",
        "09000": "9,000-10,000'",
        "10000": "10,000-11,000'", "11000": "11,000-12,000'", "12000": "12,000-13,000'", "13000": "13,000-14,000'",
        "14000": "14,000-15,000'",
        "14000GT": ">14,000'", "13000GT": ">13,000'", "12000GT": ">12,000'", "11000GT": ">11,000'",
        "10000GT": ">10,000'", "09000GT": ">9,000'", "08000GT": ">8,000'",
        "07000GT": ">7,000'", "06000GT": ">6,000'", "05000GT": ">5,000'"}

    states = {"0PNW0": "Pacific Northwest", "INMT1": "Intermountain", "INMT2": "Intermountain",
              "SOCN0": "South Continental", "NOCN0": "North Continental"}
    bandTableIndex = {"0PNW0": "06", "INMT1": "09a", "INMT2": "09b", "SOCN0": "08", "NOCN0": "07"}
    wtshTableIndex = {"0PNW0": "01", "INMT1": "04a", "INMT2": "04b", "SOCN0": "03", "NOCN0": "02"}

    abbrevs = ["0PNW0", "INMT1", "INMT2", "NOCN0", "SOCN0"]
    domain_tab = {"0PNW0": "PNW", "INMT1": "INMT", "INMT2": "INMT", "NOCN0": "NOCN", "SOCN0": "SOCN"}

    # Add a helper function to append the symbol
    def add_special_symbol(basin_name, aso_bc_basins, aso_symbol):
        """Add symbol to basin name if it's in the special list"""
        if aso_bc_basins is None or len(aso_bc_basins) == 0:
            return basin_name
        if any(bc_basin in basin_name for bc_basin in aso_bc_basins):
            return f"{basin_name}{aso_symbol}"
        return basin_name

    ## set new date structure
    date_obj = dt.strptime(rundate, "%Y%m%d")
    formatted_date = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"

    date_abrev = f"{date_obj.month}/{date_obj.day}"

    if surveys_use:
        surv_date_obj = dt.strptime(survey_date, "%Y%m%d")
        surv_date_abrev = f"{surv_date_obj.month}/{surv_date_obj.day}"
        formatted_survey_date = f"{surv_date_obj.month}/{surv_date_obj.day}/{surv_date_obj.year}"

    # copy over files
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomBand_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomBand_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomHUC6_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomHUC6_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomRegion_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomRegion_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}band_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}band_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomBand_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomBand_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomHUC6_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomHUC6_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomRegion_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomRegion_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}band_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}band_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}Wtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}Wtshd_table.csv")
    shutil.copy(results_workspace + f"SNODAS/{rundate}_band_SNODAS_swe_table.csv",
                reports_workspace + f"{rundate}_band_SNODAS_swe_table.csv")
    shutil.copy(results_workspace + f"SNODAS/{rundate}_SNODAS_swe_table.csv",
                reports_workspace + f"{rundate}_SNODAS_swe_table.csv")
    shutil.copy(results_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv",
                reports_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv")
    shutil.copy(results_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv",
                reports_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv")

    if surveys_use:
        shutil.copy(results_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv",
                    reports_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv")
        shutil.copy(results_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv",
                    reports_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv")

    # make tables folder
    tables_workspace = reports_workspace + f"/{modelRunName}/Tables/"
    os.makedirs(tables_workspace, exist_ok=True)

    # open band table and sort
    df_band = pd.read_csv(reports_workspace + f"{modelRunName}/{rundate}band_table.csv")
    df_band['region'] = df_band["SrtNmeBand"].str[:5]
    df_band['VOL_AF'] = df_band['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
    df_band['AREA_MI2'] = df_band['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
    df_band['SWE_IN'] = df_band['SWE_IN'].round(1)
    df_band['Percent'] = df_band['Percent'].round(1)

    # open and sort the sensors table
    df_bnd_sens = pd.read_csv(reports_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv")
    df_bnd_sens = df_bnd_sens[["SrtNmeBand", "SWE_freq"]]
    df_bnd_sens = df_bnd_sens.rename(columns={"SWE_freq": "sensors"})

    # open and sort the banded percent of average table
    df_band_avg = pd.read_csv(reports_workspace + f"{averageRunName}/{rundate}anomBand_table.csv")
    df_band_avg = df_band_avg[["SrtNmeBand", "Average"]]
    df_band_avg = df_band_avg.rename(columns={"Average": "Avg"})

    # open and sort SNODAS code
    df_bnd_snodas = pd.read_csv(reports_workspace + f"{rundate}_band_SNODAS_swe_table.csv")
    df_bnd_snodas = df_bnd_snodas[["SrtNmeBand", "SWE_IN"]]
    df_bnd_snodas = df_bnd_snodas.rename(columns={"SWE_IN": "SNODAS"})

    ## merge DSO
    if DSO:
        df_bnd_dso = pd.read_csv(results_workspace + f"{rundate}swe_band_table_fSCA_DSO_{fsca_version}.csv")
        df_bnd_dso = df_bnd_dso[["SrtNmeBand", "MAX", "RANGE", "MEDIAN", "MEAN"]]
        df_bnd_dso["MEAN"] = df_bnd_dso["MEAN"].round(0)
        df_bnd_dso = df_bnd_dso.rename(columns={"MEAN": "Mean Days Since Obs.", "MAX": "Max Days Since Obs."})
        df_bnd_dso["Mean Days Since Obs."] = (
                date_obj - pd.to_timedelta(pd.to_numeric(df_bnd_dso["Mean Days Since Obs."],
                                                         errors="coerce").round(0), unit="D")).dt.strftime(
            "%m/%d/%Y").fillna("NA")
        df_bnd_dso = df_bnd_dso.rename(columns={
            "Mean Days Since Obs.": "Date of Last Satellite Observation"
        })

    # merge tables together
    merged_df = pd.merge(df_band, df_band_avg, on="SrtNmeBand", how="left")
    merged_df = pd.merge(merged_df, df_bnd_sens, on="SrtNmeBand", how="left")
    merged_df = pd.merge(merged_df, df_bnd_snodas, on="SrtNmeBand", how="left")

    if DSO:
        merged_df = pd.merge(merged_df, df_bnd_dso, on="SrtNmeBand", how="left")

    if surveys_use:
        df_bnd_surv = pd.read_csv(reports_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv")
        df_bnd_surv = df_bnd_surv[["SrtNmeBand", "SWE_freq"]]
        df_bnd_surv = df_bnd_surv.rename(columns={"SWE_freq": "surveys"})
        merged_df = pd.merge(merged_df, df_bnd_surv, on="SrtNmeBand", how="left")
        merged_df['surveys'] = merged_df['surveys'].fillna('NA')

    # merge to include NAs -- Check to see if this is done multiple times
    merged_df['Avg'] = merged_df['Avg'].fillna("NA")
    merged_df['Avg'] = merged_df['Avg'].apply(lambda x: int(round(x)) if x != "NA" else x)
    merged_df['sensors'] = merged_df['sensors'].fillna('NA')

    # separate into tables for domain
    for abbrev in abbrevs:
        state_df = merged_df[merged_df['region'] == abbrev]
        state_df['Basin_rw'] = state_df['SrtNmeBand'].apply(lambda x: x[9:-8] if x[-2:] == "GT" else x[9:-6])
        # state_df['Basin_rw'] = state_df['Basin_rw'].apply(lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        state_df['Num'] = state_df['SrtNmeBand'].str[6:8].astype(int).astype(str) + '.'
        state_df['Basin'] = state_df['Num'] + " " + state_df['Basin_rw']
        state_df['Elevation Band'] = state_df['SrtNmeBand'].str[-5:]
        state_df['Elevation Band'] = state_df['SrtNmeBand'].apply(lambda x: x[-7:] if x[-2:] == "GT" else x[-5:])
        state_df['Elevation Band'] = state_df['Elevation Band'].map(elevationBands)

        if abbrev == "SOCN0":
            bands = ["7,000-8,000'", "8,000-9,000'", "9,000-10,000'", "10,000-11,000'",
                     "11,000-12,000'", "12,000-13,000'", "13,000-14,000'"]
            rows = ['33. Animas', '21. San Juan']

            # loop through elevation bands
            for band in bands:
                subset = state_df.loc[state_df['Basin'].isin(rows) & state_df['Elevation Band'].isin([band])]

                # Get San Juan row for this band and its index
                san_juan_band_mask = (state_df['Basin'] == '21. San Juan') & (state_df['Elevation Band'] == band)

                if not san_juan_band_mask.any():
                    continue

                san_juan_index = state_df[san_juan_band_mask].index[0]

                subset['VOL_AF'] = subset['VOL_AF'].apply(clean_numeric)
                subset['AREA_MI2'] = subset['AREA_MI2'].apply(clean_numeric)
                subset['SWE_IN'] = pd.to_numeric(subset['SWE_IN'], errors='coerce')
                subset['Avg'] = pd.to_numeric(subset['Avg'], errors='coerce')
                subset['Percent'] = pd.to_numeric(subset['Percent'], errors='coerce')
                subset['SNODAS'] = pd.to_numeric(subset['SNODAS'], errors='coerce')

                # Summations
                sum_vals = subset[['VOL_AF', 'AREA_MI2']].sum()

                weights = subset['AREA_MI2']

                # SWE_IN
                valid_swe = subset['SWE_IN'].notna()
                swe_weighted = (subset.loc[valid_swe, 'SWE_IN'].mul(subset.loc[valid_swe, 'AREA_MI2']).sum() /
                                subset.loc[valid_swe, 'AREA_MI2'].sum()) if valid_swe.any() else np.nan

                # SNODAS
                valid_snodas = subset['SNODAS'].notna()
                snodas_weighted = (subset.loc[valid_snodas, 'SNODAS'].mul(subset.loc[valid_snodas, 'AREA_MI2']).sum() /
                                   subset.loc[valid_snodas, 'AREA_MI2'].sum()) if valid_snodas.any() else np.nan

                # Avg (percent of average)
                valid_avg = subset['Avg'].notna()
                pct_weighted = (subset.loc[valid_avg, 'Avg'].mul(subset.loc[valid_avg, 'AREA_MI2']).sum() /
                                subset.loc[valid_avg, 'AREA_MI2'].sum()) if valid_avg.any() else np.nan

                # Percent (SCA)
                valid_pct = subset['Percent'].notna()
                sca_weighted = (subset.loc[valid_pct, 'Percent'].mul(subset.loc[valid_pct, 'AREA_MI2']).sum() /
                                subset.loc[valid_pct, 'AREA_MI2'].sum()) if valid_pct.any() else np.nan

                subset[['SWE_from_sensors', 'Num_sensors']] = subset['sensors'].apply(
                    lambda x: pd.Series(parse_sensors(x)))

                # Weighted average SWE for sensors
                if subset['Num_sensors'].sum() > 0:
                    weighted_swe = (subset['SWE_from_sensors'] * subset['Num_sensors']).sum() / subset[
                        'Num_sensors'].sum()
                    total_sensors = subset['Num_sensors'].sum()
                    sensors_weighted_str = f"{weighted_swe:.1f} ( {total_sensors:.0f} )"
                else:
                    sensors_weighted_str = "NA"

                # Update the San Juan row IN PLACE with combined weighted values
                state_df.at[san_juan_index, 'Basin'] = '21. San Juan**'
                state_df.at[san_juan_index, 'VOL_AF'] = sum_vals['VOL_AF']
                state_df.at[san_juan_index, 'AREA_MI2'] = sum_vals['AREA_MI2']
                state_df.at[san_juan_index, 'SWE_IN'] = swe_weighted
                state_df.at[san_juan_index, 'Avg'] = pct_weighted
                state_df.at[san_juan_index, 'Avg'] = int(round(pct_weighted)) if pd.notna(pct_weighted) else np.nan
                state_df.at[san_juan_index, 'SNODAS'] = snodas_weighted
                state_df.at[san_juan_index, 'Percent'] = sca_weighted
                state_df.at[san_juan_index, 'sensors'] = sensors_weighted_str

                if surveys_use:
                    subset[['SWE_from_surveys', 'Num_surveys']] = subset['surveys'].apply(
                        lambda x: pd.Series(parse_sensors(x)))

                    # Weighted average SWE for sensors
                    if subset['Num_surveys'].sum() > 0:
                        weighted_swe = (subset['SWE_from_surveys'] * subset['Num_surveys']).sum() / subset[
                            'Num_surveys'].sum()
                        total_surveys = subset['Num_surveys'].sum()
                        surveys_weighted_str = f"{weighted_swe:.1f} ( {total_surveys:.0f} )"
                    else:
                        surveys_weighted_str = "NA"

                    state_df.at[san_juan_index, 'surveys'] = surveys_weighted_str


                # assert combined_row['AREA_MI2'] == subset['AREA_MI2'].sum()
        state_df['VOL_AF'] = state_df['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
        state_df['AREA_MI2'] = state_df['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
        state_df['sensors'] = state_df['sensors'].fillna('NA')
        state_df['VOL_AF'] = state_df['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
        state_df['AREA_MI2'] = state_df['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
        state_df['SWE_IN'] = state_df['SWE_IN'].round(1)
        state_df['Percent'] = state_df['Percent'].round(1)
        state_df['SNODAS'] = state_df['SNODAS'].round(1)

        # state_df['Avg'] = state_df['Avg'].apply(lambda x: int(round(x)) if x != "NA" else x)
        state_df['Avg'] = pd.to_numeric(state_df['Avg'], errors='coerce')
        # Now you can safely compare and cap at 300
        # state_df.loc[state_df['Avg'] > 300, 'Avg'] = 300
        #
        # # Convert to string for formatting
        # state_df['Avg'] = state_df['Avg'].astype(str)
        # state_df.loc[state_df['Avg'] == '300.0', 'Avg'] = '300†'
        # state_df.loc[state_df['Avg'] == 'nan', 'Avg'] = 'NA'

        # edit and export
        if not surveys_use:
            df_band_tbl = state_df[
                ['Basin', 'Elevation Band', "Avg", "SWE_IN", "Percent", "AREA_MI2", 'VOL_AF', "sensors", "SNODAS", "Date of Last Satellite Observation"]]

            # for export
            df_band_export = state_df[
                ['Basin', 'Elevation Band', "Avg", 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors",  "SNODAS", "Date of Last Satellite Observation"]]
            df_band_export = df_band_export.rename(
                columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                         "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "SNODAS": "SNODAS (in.)*"})
            top_header = ["", "", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                          formatted_date, formatted_date, formatted_date]
            df_band_export['Basin'] = df_band_export['Basin'].str.replace('Grande Ronde-Burnt-Powder_Imnaha',
                                                                          'Grande Ronde-Burnt-Powder-Imnaha',
                                                                          regex=False)
            df_band_export['Basin'] = df_band_export['Basin'].apply(
                lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
            df_band_export.columns = pd.MultiIndex.from_arrays(
                [top_header, df_band_export.columns]
            )
            df_band_export.to_csv(
                tables_workspace + f"{abbrev}_{rundate}_table{bandTableIndex[f'{abbrev}']}.csv", index=False, encoding='utf-8-sig')

        if surveys_use:
            df_band_tbl = state_df[
                ['Basin', 'Elevation Band', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "surveys",
                 "SNODAS", "Date of Last Satellite Observation"]]

            # for export
            df_band_export = state_df[
                ["Basin", 'Elevation Band', "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "surveys",
                 "SNODAS", "Date of Last Satellite Observation"]]
            df_band_export = df_band_export.rename(
                columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                         "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "surveys": "Surveys",
                         "SNODAS": "SNODAS (in.)*"})
            top_header = ["", "", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                          formatted_date, survey_date, formatted_date, formatted_date]
            df_band_export['Basin'] = df_band_export['Basin'].str.replace('Grande Ronde-Burnt-Powder_Imnaha',
                                                                          'Grande Ronde-Burnt-Powder-Imnaha',
                                                                          regex=False)
            df_band_export['Basin'] = df_band_export['Basin'].apply(
                lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
            df_band_export.columns = pd.MultiIndex.from_arrays(
                [top_header, df_band_export.columns]
            )
            df_band_export.to_csv(
                tables_workspace + f"{abbrev}_{rundate}_table{bandTableIndex[f'{abbrev}']}.csv", index=False, encoding='utf-8-sig')

        df_band_tbl.to_csv(tables_workspace + f"{abbrev}_{rundate}_table{bandTableIndex[f'{abbrev}']}_raw.csv",
                           index=False)

    ###
    print('Moving on to watershed table')
    # getting watershed table
    df_wtshd = pd.read_csv(reports_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv")
    df_wtshd['SWE_IN'] = df_wtshd['SWE_IN'].round(1)
    df_wtshd['Percent'] = df_wtshd['Percent'].round(1)
    df_wtshd['region'] = df_wtshd["SrtName"].str[:5]

    # get and sort the sensors table
    df_wtshd_sens = pd.read_csv(reports_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv")
    df_wtshd_sens = df_wtshd_sens[["SrtName", "SWE_freq"]]
    df_wtshd_sens = df_wtshd_sens.rename(columns={"SWE_freq": "sensors"})

    # get and sort the percent of average table
    df_wtshd_avg = pd.read_csv(reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    df_wtshd_avg = df_wtshd_avg[["SrtName", "Average"]]
    df_wtshd_avg = df_wtshd_avg.rename(columns={"Average": "Avg"})

    # open and sort SNODAS code
    df_wtshd_snodas = pd.read_csv(reports_workspace + f"{rundate}_SNODAS_swe_table.csv")
    df_wtshd_snodas = df_wtshd_snodas[["SrtName", "SWE_IN"]]
    df_wtshd_snodas = df_wtshd_snodas.rename(columns={"SWE_IN": "SNODAS"})

    if DSO:
        df_wtsh_dso = pd.read_csv(results_workspace + f"{rundate}swe_table_fSCA_DSO_{fsca_version}.csv")
        df_wtsh_dso = df_wtsh_dso[["SrtName", "MAX", "RANGE", "MEDIAN", "MEAN"]]
        df_wtsh_dso["MEAN"] = df_wtsh_dso["MEAN"].round(0)
        df_wtsh_dso = df_wtsh_dso.rename(columns={"MEAN": "Mean Days Since Obs.", "MAX": "Max Days Since Obs."})
        df_wtsh_dso["Mean Days Since Obs."] = (
                date_obj - pd.to_timedelta(pd.to_numeric(df_wtsh_dso["Mean Days Since Obs."],
                                                         errors="coerce").round(0), unit="D")).dt.strftime(
            "%m/%d/%Y").fillna("NA")
        df_wtsh_dso = df_wtsh_dso.rename(columns={
            "Mean Days Since Obs.": "Date of Last Satellite Observation"
        })

    # merge tables together
    merged_wtshd_df = pd.merge(df_wtshd, df_wtshd_avg, on="SrtName", how="left")
    merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_sens, on="SrtName", how="left")
    merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_snodas, on="SrtName", how="left")
    if DSO:
        merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtsh_dso, on="SrtName", how="left")

    if surveys_use:
        df_wtshd_surv = pd.read_csv(reports_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv")
        df_wtshd_surv = df_wtshd_surv[["SrtName", "SWE_freq"]]
        df_wtshd_surv = df_wtshd_surv.rename(columns={"SWE_freq": "surveys"})
        merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_surv, on="SrtName", how="left")
        merged_wtshd_df['surveys'] = merged_wtshd_df['surveys'].fillna('NA')

    # merge to include NAs -- Check to see if this is done multiple times
    merged_wtshd_df['Avg'] = merged_wtshd_df['Avg'].fillna("NA")
    merged_wtshd_df['Avg'] = merged_wtshd_df['Avg'].apply(lambda x: int(round(x)) if x != "NA" else x)
    merged_wtshd_df['sensors'] = merged_wtshd_df['sensors'].fillna('NA')

    # separate into tables for domain
    for abbrev in abbrevs:
        state_wtshd_df = merged_wtshd_df[merged_wtshd_df['region'] == abbrev]
        state_wtshd_df['Basin_rw'] = state_wtshd_df['SrtName'].str[9:]
        # state_wtshd_df['Basin_rw'] = state_wtshd_df['Basin_rw'].apply(lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        state_wtshd_df['Num'] = state_wtshd_df['SrtName'].str[6:8].astype(int).astype(str) + '.'
        state_wtshd_df['Basin'] = state_wtshd_df['Num'] + " " + state_wtshd_df['Basin_rw']

        if abbrev == "SOCN0":
            for c in ['VOL_AF', 'AREA_MI2']:
                state_wtshd_df[c] = (
                    state_wtshd_df[c]
                    .astype(str)
                    .str.replace(',', '', regex=False)
                    .astype(float)
                )

            rows = ['33. Animas', '21. San Juan']
            subset = state_wtshd_df.loc[state_wtshd_df['Basin'].isin(rows)]

            # Get San Juan row and its index
            san_juan_mask = state_wtshd_df['Basin'] == '21. San Juan'
            san_juan_index = state_wtshd_df[san_juan_mask].index[0]

            # Summations
            sum_vals = subset[['VOL_AF', 'AREA_MI2']].sum()

            weights = subset['AREA_MI2']

            # SWE_IN
            valid_swe = subset['SWE_IN'].notna()
            swe_weighted = (subset.loc[valid_swe, 'SWE_IN'].mul(subset.loc[valid_swe, 'AREA_MI2']).sum() /
                            subset.loc[valid_swe, 'AREA_MI2'].sum()) if valid_swe.any() else np.nan

            # SNODAS
            valid_snodas = subset['SNODAS'].notna()
            snodas_weighted = (subset.loc[valid_snodas, 'SNODAS'].mul(subset.loc[valid_snodas, 'AREA_MI2']).sum() /
                               subset.loc[valid_snodas, 'AREA_MI2'].sum()) if valid_snodas.any() else np.nan

            # Avg (percent of average)
            valid_avg = subset['Avg'].notna()
            pct_weighted = (subset.loc[valid_avg, 'Avg'].mul(subset.loc[valid_avg, 'AREA_MI2']).sum() /
                            subset.loc[valid_avg, 'AREA_MI2'].sum()) if valid_avg.any() else np.nan

            # Percent (SCA)
            valid_pct = subset['Percent'].notna()
            sca_weighted = (subset.loc[valid_pct, 'Percent'].mul(subset.loc[valid_pct, 'AREA_MI2']).sum() /
                            subset.loc[valid_pct, 'AREA_MI2'].sum()) if valid_pct.any() else np.nan

            subset[['SWE_from_sensors', 'Num_sensors']] = subset['sensors'].apply(
                lambda x: pd.Series(parse_sensors(x)))

            # Weighted average SWE for sensors
            if subset['Num_sensors'].sum() > 0:
                weighted_swe = (subset['SWE_from_sensors'] * subset['Num_sensors']).sum() / subset['Num_sensors'].sum()
                total_sensors = subset['Num_sensors'].sum()
                sensors_weighted_str = f"{weighted_swe:.1f} ( {total_sensors:.0f} )"
            else:
                sensors_weighted_str = "NA"

            # Update the San Juan row IN PLACE with combined weighted values
            state_wtshd_df.at[san_juan_index, 'Basin'] = '21. San Juan**'
            state_wtshd_df.at[san_juan_index, 'VOL_AF'] = sum_vals['VOL_AF']
            state_wtshd_df.at[san_juan_index, 'AREA_MI2'] = sum_vals['AREA_MI2']
            state_wtshd_df.at[san_juan_index, 'SWE_IN'] = swe_weighted
            state_wtshd_df.at[san_juan_index, 'Avg'] = pct_weighted
            state_wtshd_df.at[san_juan_index, 'Avg'] = int(round(pct_weighted)) if pd.notna(pct_weighted) else np.nan
            state_wtshd_df.at[san_juan_index, 'SNODAS'] = snodas_weighted
            state_wtshd_df.at[san_juan_index, 'Percent'] = sca_weighted
            state_wtshd_df.at[san_juan_index, 'sensors'] = sensors_weighted_str

            if surveys_use:
                subset[['SWE_from_surveys', 'Num_surveys']] = subset['surveys'].apply(
                    lambda x: pd.Series(parse_sensors(x)))

                # Weighted average SWE for sensors
                if subset['Num_surveys'].sum() > 0:
                    weighted_swe = (subset['SWE_from_surveys'] * subset['Num_surveys']).sum() / subset[
                        'Num_surveys'].sum()
                    total_surveys = subset['Num_surveys'].sum()
                    surveys_weighted_str = f"{weighted_swe:.1f} ( {total_surveys:.0f} )"
                else:
                    surveys_weighted_str = "NA"

                state_wtshd_df.at[san_juan_index, 'surveys'] = surveys_weighted_str

        state_wtshd_df['VOL_AF'] = state_wtshd_df['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
        state_wtshd_df['AREA_MI2'] = state_wtshd_df['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
        state_wtshd_df['SWE_IN'] = state_wtshd_df['SWE_IN'].round(1)
        state_wtshd_df['Percent'] = state_wtshd_df['Percent'].round(1)
        state_wtshd_df['Avg'] = state_wtshd_df['Avg'].fillna("NA")
        state_wtshd_df['SNODAS'] = state_wtshd_df['SNODAS'].round(1)

        # state_wtshd_df.loc[state_wtshd_df['Avg'] > 300, 'Avg'] = 300
        # state_wtshd_df['Avg'] = state_wtshd_df['Avg'].astype(str)
        # state_wtshd_df.loc[state_wtshd_df['Avg'] == '300', 'Avg'] = '300†'
        # state_wtshd_df.loc[state_wtshd_df['Avg'] == '<NA>', 'Avg'] = 'NA'

        if not surveys_use:
            df_wtshd_tbl = state_wtshd_df[
                ['Basin', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "SNODAS", "Date of Last Satellite Observation"]]

            # for export
            df_wtshd_export = state_wtshd_df[
                ["Basin", "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "SNODAS", "Date of Last Satellite Observation"]]
            df_wtshd_export = df_wtshd_export.rename(
                columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                         "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "SNODAS": "SNODAS (in.)*"})
            top_header = ["", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                          formatted_date, formatted_date, formatted_date]
            df_wtshd_export['Basin'] = df_wtshd_export['Basin'].str.replace('Grande Ronde-Burnt-Powder_Imnaha',
                                                                            'Grande Ronde-Burnt-Powder-Imnaha',
                                                                            regex=False)
            df_wtshd_export['Basin'] = df_wtshd_export['Basin'].apply(
                lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
            df_wtshd_export.columns = pd.MultiIndex.from_arrays(
                [top_header, df_wtshd_export.columns]
            )
            df_wtshd_export.to_csv(
                tables_workspace + f"{abbrev}_{rundate}_table{wtshTableIndex[f'{abbrev}']}.csv", index=False, encoding='utf-8-sig')



        if surveys_use:
            df_wtshd_tbl = state_wtshd_df[
                ['Basin', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "surveys", "SNODAS", "Date of Last Satellite Observation"]]

            # for export
            df_wtshd_export = state_wtshd_df[
                ["Basin", "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "surveys", "SNODAS", "Date of Last Satellite Observation"]]
            df_wtshd_export = df_wtshd_export.rename(
                columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                         "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "SNODAS": "SNODAS (in.)*"})
            top_header = ["", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                          formatted_date, survey_date, formatted_date,formatted_date]
            df_wtshd_export['Basin'] = df_wtshd_export['Basin'].str.replace('Grande Ronde-Burnt-Powder_Imnaha',
                                                                            'Grande Ronde-Burnt-Powder-Imnaha',
                                                                            regex=False)
            df_wtshd_export['Basin'] = df_wtshd_export['Basin'].apply(
                lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
            df_wtshd_export.columns = pd.MultiIndex.from_arrays(
                [top_header, df_wtshd_export.columns]
            )
            df_wtshd_export.to_csv(
                tables_workspace + f"{abbrev}_{rundate}_table{wtshTableIndex[f'{abbrev}']}.csv", index=False, encoding='utf-8-sig')

        df_wtshd_tbl.to_csv(tables_workspace + f"{abbrev}_{rundate}_table{wtshTableIndex[f'{abbrev}']}_raw.csv", index=False)

def SNM_tables_for_report_final(rundate, modelRunName, averageRunName, results_workspace, reports_workspace,
                          aso_bc_basins, aso_symbol,survey_date=None,surveys_use=False, DSO=False, fsca_version="final"):
    os.makedirs(reports_workspace + f"{modelRunName}", exist_ok=True)
    # dictionaries
    elevationBands = {
        "-1000": "< 0", "00000": "0", "01000": "1,000-2,000'", "02000": "2,000-3,000'", "03000": "3,000-4,000'",
        "04000": "4,000-5,000'",
        "05000": "5,000-6,000'", "06000": "6,000-7,000'", "07000": "7,000-8,000'", "08000": "8,000-9,000'",
        "09000": "9,000-10,000'",
        "10000": "10,000-11,000'", "11000": "11,000-12,000'", "12000": "12,000-13,000'", "13000": "13,000-14,000'",
        "14000": "14,000-15,000'",
        "14000GT": ">14,000'", "13000GT": ">13,000'", "12000GT": ">12,000'", "11000GT": ">11,000'",
        "10000GT": ">10,000'", "09000GT": ">9,000'", "08000GT": ">8,000'",
        "07000GT": ">7,000'", "06000GT": ">6,000'", "05000GT": ">5,000'"}

    # Add a helper function to append the symbol
    def add_special_symbol(basin_name, aso_bc_basins, aso_symbol):
        """Add symbol to basin name if it's in the special list"""
        if aso_bc_basins is None or len(aso_bc_basins) == 0:
            return basin_name
        if any(bc_basin in basin_name for bc_basin in aso_bc_basins):
            return f"{basin_name}{aso_symbol}"
        return basin_name

    ## set new date structure
    date_obj = dt.strptime(rundate, "%Y%m%d")
    formatted_date = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"
    date_abrev = f"{date_obj.month}/{date_obj.day}"

    if surveys_use:
        surv_date_obj = dt.strptime(survey_date, "%Y%m%d")
        surv_date_abrev = f"{surv_date_obj.month}/{surv_date_obj.day}"
        formatted_survey_date = f"{surv_date_obj.month}/{surv_date_obj.day}/{surv_date_obj.year}"

    # copy over files
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomBand_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomBand_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}band_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}band_table.csv")
    shutil.copy(results_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv",
                reports_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomBand_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomBand_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}band_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}band_table.csv")
    shutil.copy(results_workspace + f"{averageRunName}/{rundate}Wtshd_table.csv",
                reports_workspace + f"{averageRunName}/{rundate}Wtshd_table.csv")
    shutil.copy(results_workspace + f"SNODAS/{rundate}_band_SNODAS_swe_table.csv",
                reports_workspace + f"{rundate}_band_SNODAS_swe_table.csv")
    shutil.copy(results_workspace + f"SNODAS/{rundate}_SNODAS_swe_table.csv",
                reports_workspace + f"{rundate}_SNODAS_swe_table.csv")
    shutil.copy(results_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv",
                reports_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv")
    shutil.copy(results_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv",
                reports_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv")

    if surveys_use:
        shutil.copy(results_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv",
                    reports_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv")
        shutil.copy(results_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv",
                    reports_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv")

    # make tables folder
    tables_workspace = reports_workspace + f"/{modelRunName}/Tables/"
    os.makedirs(tables_workspace, exist_ok=True)

    # open band table and sort
    df_band = pd.read_csv(reports_workspace + f"{modelRunName}/{rundate}band_table.csv")
    df_band['VOL_AF'] = df_band['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
    df_band['AREA_MI2'] = df_band['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
    df_band['SWE_IN'] = df_band['SWE_IN'].round(1)
    df_band['Percent'] = df_band['Percent'].round(1)

    # open and sort the sensors table
    df_bnd_sens = pd.read_csv(reports_workspace + f"{rundate}_sensors_BandWtshd_Intersect.csv")
    df_bnd_sens = df_bnd_sens[["SrtNmeBand", "SWE_freq"]]
    df_bnd_sens = df_bnd_sens.rename(columns={"SWE_freq": "sensors"})

    # open and sort the banded percent of average table
    df_band_avg = pd.read_csv(reports_workspace + f"{averageRunName}/{rundate}anomBand_table.csv")
    df_band_avg = df_band_avg[["SrtNmeBand", "Average"]]
    df_band_avg = df_band_avg.rename(columns={"Average": "Avg"})

    # open and sort SNODAS code
    df_bnd_snodas = pd.read_csv(reports_workspace + f"{rundate}_band_SNODAS_swe_table.csv")
    df_bnd_snodas = df_bnd_snodas[["SrtNmeBand", "SWE_IN"]]
    df_bnd_snodas = df_bnd_snodas.rename(columns={"SWE_IN": "SNODAS"})
    df_bnd_snodas['SNODAS'] = df_bnd_snodas['SNODAS'].round(1)

    if DSO:
        df_band_dso = pd.read_csv(reports_workspace + f"{rundate}swe_band_table_fSCA_DSO_{fsca_version}.csv")
        df_band_dso = df_band_dso[["SrtNmeBand", "MAX", "RANGE", "MEDIAN", "MEAN"]]
        df_band_dso['MEAN'] = df_band_dso['MEAN'].round(0)
        df_band_dso = df_band_dso.rename(columns={"MEAN": "Mean Days Since Obs.", "MAX": "Max Days Since Obs."})
        df_band_dso["Mean Days Since Obs."] = (
                date_obj - pd.to_timedelta(pd.to_numeric(df_band_dso["Mean Days Since Obs."],
                                                         errors="coerce").round(0), unit="D")).dt.strftime(
            "%m/%d/%Y").fillna("NA")
        df_band_dso = df_band_dso.rename(columns={
            "Mean Days Since Obs.": "Date of Last Satellite Observation"
        })

    # merge tables together
    merged_df = pd.merge(df_band, df_band_avg, on="SrtNmeBand", how="left")
    merged_df = pd.merge(merged_df, df_bnd_sens, on="SrtNmeBand", how="left")
    merged_df = pd.merge(merged_df, df_bnd_snodas, on="SrtNmeBand", how="left")

    if DSO:
        merged_df = pd.merge(merged_df, df_band_dso, on="SrtNmeBand", how="left")

    if surveys_use:
        df_bnd_surv = pd.read_csv(reports_workspace + f"{rundate}_surveys_BandWtshd_Intersect.csv")
        df_bnd_surv = df_bnd_surv[["SrtNmeBand", "SWE_freq"]]
        df_bnd_surv = df_bnd_surv.rename(columns={"SWE_freq": "surveys"})
        merged_df = pd.merge(merged_df, df_bnd_surv, on="SrtNmeBand", how="left")
        merged_df['surveys'] = merged_df['surveys'].fillna('NA')

    # merge to include NAs -- Check to see if this is done multiple times
    merged_df['Avg'] = pd.to_numeric(merged_df['Avg'], errors='coerce')
    merged_df['Avg'] = merged_df['Avg'].apply(lambda x: int(round(x)) if pd.notna(x) else x)
    merged_df['sensors'] = merged_df['sensors'].fillna('NA')

    # merged_df.loc[merged_df['Avg'] > 300, 'Avg'] = 300
    # merged_df['Avg'] = merged_df['Avg'].astype(str)
    # merged_df.loc[merged_df['Avg'] == '300', 'Avg'] = '300†'
    # merged_df.loc[merged_df['Avg'] == 'nan', 'Avg'] = 'NA'

    # separate into tables for domain
    merged_df['Basin_rw'] = merged_df['SrtNmeBand'].apply(lambda x: x[2:-7] if x[-2:] == "GT" else x[2:-5])
    # merged_df['Basin_rw'] = merged_df['Basin_rw'].apply(lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
    merged_df['Num'] = merged_df['SrtNmeBand'].str[:2].astype(int).astype(str) + '.'
    merged_df['Basin'] = merged_df['Num'] + " " + merged_df['Basin_rw']
    merged_df['Elevation Band'] = merged_df['SrtNmeBand'].apply(lambda x: x[-7:] if x[-2:] == "GT" else x[-5:])
    merged_df['Elevation Band'] = merged_df['Elevation Band'].map(elevationBands)

    # edit and export
    if not surveys_use:
        df_band_tbl = merged_df[
            ['Basin', 'Elevation Band', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "SNODAS", "Date of Last Satellite Observation"]]

        # for export
        df_band_export = merged_df[
            ["Basin", 'Elevation Band', "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "SNODAS", "Date of Last Satellite Observation"]]
        df_band_export = df_band_export.rename(
            columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                     "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "SNODAS": "SNODAS (in.)*"})
        top_header = ["", "", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                      formatted_date, formatted_date, formatted_date]
        df_band_export['Basin'] = df_band_export['Basin'].str.replace('Tuolomne', 'Tuolumne', regex=False)
        df_band_export['Basin'] = df_band_export['Basin'].apply(
            lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        df_band_export.columns = pd.MultiIndex.from_arrays(
            [top_header, df_band_export.columns]
        )
        df_band_export.to_csv(
            tables_workspace + f"SNM_{rundate}_table10.csv", index=False, encoding='utf-8-sig')

    if surveys_use:
        df_band_tbl = merged_df[
            ['Basin', 'Elevation Band', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "surveys",
             "SNODAS", "Mean Days Since SCA Obs."]]

        # for export
        df_band_export = merged_df[
            ["Basin", 'Elevation Band', "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "surveys",
             "SNODAS", "Mean Days Since SCA Obs."]]
        df_band_export = df_band_export.rename(
            columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                     "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "surveys": "Surveys",
                     "SNODAS": "SNODAS (in.)*"})
        top_header = ["", "", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                      formatted_date, formatted_survey_date, formatted_date, formatted_date, formatted_date]
        df_band_export['Basin'] = df_band_export['Basin'].str.replace('Tuolomne', 'Tuolumne', regex=False)
        df_band_export['Basin'] = df_band_export['Basin'].apply(
            lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        df_band_export.columns = pd.MultiIndex.from_arrays(
            [top_header, df_band_export.columns]
        )
        df_band_export.to_csv(
            tables_workspace + f"SNM_{rundate}_table10.csv", index=False, encoding='utf-8-sig')

        # check for standard deviation values
        swe_exceeded = pd.to_numeric(df_band_tbl['SWE_IN'], errors='coerce')
        avg_exceeded = pd.to_numeric(df_band_tbl['Avg'], errors='coerce')
        swe_threshold = swe_exceeded.max() + 2 * swe_exceeded.std()
        avg_threshold = avg_exceeded.max() + 2 * avg_exceeded.std()
        swe_exceeds = df_band_tbl.loc[swe_exceeded > swe_threshold]
        avg_exceeds = df_band_tbl.loc[avg_exceeded > avg_threshold]
        print("SWE rows exceeding threshold:")
        print(swe_exceeds)

        df_band_tbl.to_csv(tables_workspace + f"SNM_{rundate}_table10_raw.csv",
                           index=False)

    ###
    print('Moving on to watershed table')
    # getting watershed table
    df_wtshd = pd.read_csv(reports_workspace + f"{modelRunName}/{rundate}Wtshd_table.csv")
    df_wtshd['VOL_AF'] = df_wtshd['VOL_AF'].apply(lambda x: f"{x:,.0f}" if isinstance(x, (int, float)) else x)
    df_wtshd['AREA_MI2'] = df_wtshd['AREA_MI2'].apply(lambda x: f"{x:,.1f}" if isinstance(x, (int, float)) else x)
    df_wtshd['SWE_IN'] = df_wtshd['SWE_IN'].round(1)
    df_wtshd['Percent'] = df_wtshd['Percent'].round(1)
    df_wtshd['region'] = df_wtshd["SrtName"].str[:5]

    # get and sort the sensors table
    df_wtshd_sens = pd.read_csv(reports_workspace + f"{rundate}_sensors_Wtshd_Intersect_stat.csv")
    df_wtshd_sens = df_wtshd_sens[["SrtName", "SWE_freq"]]
    df_wtshd_sens = df_wtshd_sens.rename(columns={"SWE_freq": "sensors"})

    # get and sort the percent of average table
    df_wtshd_avg = pd.read_csv(reports_workspace + f"{averageRunName}/{rundate}anomWtshd_table.csv")
    df_wtshd_avg = df_wtshd_avg[["SrtName", "Average"]]
    df_wtshd_avg = df_wtshd_avg.rename(columns={"Average": "Avg"})

    # open and sort SNODAS code
    df_wtshd_snodas = pd.read_csv(reports_workspace + f"{rundate}_SNODAS_swe_table.csv")
    df_wtshd_snodas = df_wtshd_snodas[["SrtName", "SWE_IN"]]
    df_wtshd_snodas = df_wtshd_snodas.rename(columns={"SWE_IN": "SNODAS"})
    df_wtshd_snodas['SNODAS'] = df_wtshd_snodas['SNODAS'].round(1)

    if DSO:
        df_wtshd_dso = pd.read_csv(results_workspace + f"{rundate}swe_table_fSCA_DSO_{fsca_version}.csv")
        df_wtshd_dso = df_wtshd_dso[["SrtName", "MAX", "RANGE", "MEDIAN", "MEAN"]]
        df_wtshd_dso["MEAN"] = df_wtshd_dso["MEAN"].round(0)
        df_wtshd_dso = df_wtshd_dso.rename(columns={"MEAN": "Mean Days Since Obs.", "MAX": "Max Days Since Obs."})
        df_wtshd_dso["Mean Days Since Obs."] = (
                date_obj - pd.to_timedelta(pd.to_numeric(df_wtshd_dso["Mean Days Since Obs."],
                                                         errors="coerce").round(0), unit="D")).dt.strftime(
            "%m/%d/%Y").fillna("NA")
        df_wtshd_dso = df_wtshd_dso.rename(columns={
            "Mean Days Since Obs.": "Date of Last Satellite Observation"
        })

    # merge tables together
    merged_wtshd_df = pd.merge(df_wtshd, df_wtshd_avg, on="SrtName", how="left")
    merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_sens, on="SrtName", how="left")
    merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_snodas, on="SrtName", how="left")

    if DSO:
        merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_dso, on="SrtName", how="left")

    if surveys_use:
        df_wtshd_surv = pd.read_csv(reports_workspace + f"{rundate}_surveys_Wtshd_Intersect.csv")
        df_wtshd_surv = df_wtshd_surv[["SrtName", "SWE_freq"]]
        df_wtshd_surv = df_wtshd_surv.rename(columns={"SWE_freq": "surveys"})
        merged_wtshd_df = pd.merge(merged_wtshd_df, df_wtshd_surv, on="SrtName", how="left")
        merged_wtshd_df['surveys'] = merged_wtshd_df['surveys'].fillna('NA')

    # merge to include NAs -- Check to see if this is done multiple times
    merged_wtshd_df['sensors'] = merged_wtshd_df['sensors'].fillna('NA')

    merged_wtshd_df['Avg'] = pd.to_numeric(merged_wtshd_df['Avg'], errors='coerce')
    merged_wtshd_df['Avg'] = merged_wtshd_df['Avg'].apply(lambda x: int(round(x)) if pd.notna(x) else x)
    # merged_wtshd_df.loc[merged_wtshd_df['Avg'] > 300, 'Avg'] = 300
    # merged_wtshd_df['Avg'] = merged_wtshd_df['Avg'].astype(str)
    # merged_wtshd_df.loc[merged_wtshd_df['Avg'] == '300', 'Avg'] = '300†'
    # merged_wtshd_df.loc[merged_wtshd_df['Avg'] == '<NA>', 'Avg'] = 'NA'

    # separate into tables for domain
    merged_wtshd_df['Basin_rw'] = merged_wtshd_df['SrtName'].str[2:]
    # merged_wtshd_df['Basin_rw'] = merged_wtshd_df['Basin_rw'].apply(
        # lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
    merged_wtshd_df['Num'] = merged_wtshd_df['SrtName'].str[:2].astype(int).astype(str) + '.'
    merged_wtshd_df['Basin'] = merged_wtshd_df['Num'] + " " + merged_wtshd_df['Basin_rw']

    # edit and export
    if not surveys_use:
        df_wtshd_tbl = merged_wtshd_df[
            ['Basin', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "SNODAS", "Date of Last Satellite Observation"]]

        # for export
        df_wtshd_export = merged_wtshd_df[
            ["Basin", "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "SNODAS", "Date of Last Satellite Observation"]]
        df_wtshd_export = df_wtshd_export.rename(
            columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                     "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "SNODAS": "SNODAS (in.)*"})
        top_header = ["", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                      formatted_date, formatted_date, formatted_date]
        df_wtshd_export['Basin'] = df_wtshd_export['Basin'].str.replace('Tuolomne', 'Tuolumne', regex=False)
        df_wtshd_export['Basin'] = df_wtshd_export['Basin'].apply(
            lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        df_wtshd_export.columns = pd.MultiIndex.from_arrays(
            [top_header, df_wtshd_export.columns]
        )
        df_wtshd_export.to_csv(
            tables_workspace + f"SNM_{rundate}_table05.csv", index=False, encoding='utf-8-sig')

    if surveys_use:
        df_wtshd_tbl = merged_wtshd_df[
            ['Basin', 'SWE_IN', "Percent", "AREA_MI2", 'VOL_AF', "sensors", "Avg", "surveys", "SNODAS","Date of Last Satellite Observation"]]

        # for export
        df_wtshd_export = merged_wtshd_df[
            ["Basin", "Avg", "SWE_IN", "Percent", "VOL_AF", "AREA_MI2", "sensors", "surveys", "SNODAS", "Date of Last Satellite Observation"]]
        df_wtshd_export = df_wtshd_export.rename(
            columns={"Avg": f"%{date_abrev} Avg.", "SWE_IN": "SWE (in)", "Percent": "%SCA",
                     "VOL_AF": "Vol (AF)", "AREA_MI2": "Area (mi2)", "sensors": "Pillows", "surveys":"Surveys","SNODAS": "SNODAS (in.)"})
        top_header = ["", formatted_date, formatted_date, formatted_date, formatted_date, formatted_date,
                      formatted_date, formatted_survey_date, formatted_date, formatted_date, formatted_date]
        df_wtshd_export['Basin'] = df_wtshd_export['Basin'].str.replace('Tuolomne', 'Tuolumne', regex=False)
        df_wtshd_export['Basin'] = df_wtshd_export['Basin'].apply(
            lambda x: add_special_symbol(x, aso_bc_basins, aso_symbol))
        df_wtshd_export.columns = pd.MultiIndex.from_arrays(
            [top_header, df_wtshd_export.columns]
        )
        df_wtshd_export.to_csv(
                tables_workspace + f"SNM_{rundate}_table05.csv", index=False, encoding='utf-8-sig')

    df_wtshd_tbl.to_csv(tables_workspace + f"SNM_{rundate}_table05_raw.csv",
                        index=False)

def WW_table_edits_provisional(rundate, out_folder, csv_path, domain_list, swe_in_cap=400,
                               per_avg_cap=300, DOS_threshold=7, DSO=False, version: str = "provisional"):

    ## set new date structure
    date_obj = dt.strptime(rundate, "%Y%m%d")
    formatted_date = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"
    date_abrev = f"{date_obj.month}/{date_obj.day}"

    # create forUpload table
    os.makedirs(out_folder, exist_ok=True)
    domain_tab = {"0PNW0": "PNW", "INMT1": "INMT", "INMT2": "INMT", "NOCN0": "NOCN", "SOCN0": "SOCN"}
    grouped_tables = defaultdict(list)

    # EDIT TRACKERS
    total_swe_edits = 0
    total_avg_edits = 0
    total_dos_edits = 0

    for domain in domain_list:
        # Find all CSVs belonging to this domain
        pattern = os.path.join(
            csv_path,
            f"{domain}_{rundate}_table*.csv"
        )

        # Exclude raw CSV files
        csv_files = sorted([
            file for file in glob.glob(pattern)
            if not file.endswith("_raw.csv")
        ])

        for file in csv_files:

            filename = os.path.basename(file)

            # Identify table type
            table_num = filename.split("_table")[-1][:2]

            if table_num in ["01", "02", "03", "04"]:
                table_type = "summary"
            elif table_num in ["06", "07", "08", "09"]:
                table_type = "elevation"
            else:
                continue

            final_domain = domain_tab[domain]

            # Read actual column names from second header row
            df = pd.read_csv(file, header=1, keep_default_na=False)

            # ====================================================
            # 3. MASK SWE > 400
            # ====================================================
            mask = (
                pd.to_numeric(
                    df["SWE (in)"],
                    errors="coerce"
                ) > swe_in_cap
            )

            n_swe = int(mask.sum())
            total_swe_edits += n_swe

            df.loc[mask, ["SWE (in)", "Vol (AF)"]] = "-"

            # ====================================================
            # 4. CAP PERCENT AVERAGE > 300
            # ====================================================
            avg_col = f"%{date_abrev} Avg."
            n_avg = 0

            if avg_col in df.columns:
                mask = (
                    pd.to_numeric(
                        df[avg_col],
                        errors="coerce"
                    ) > per_avg_cap
                )

                n_avg = int(mask.sum())
                total_avg_edits += n_avg

                df.loc[mask, avg_col] = f">{per_avg_cap}†"

            # ====================================================
            # 5. APPEND DOUBLE DAGGER FOR DAYS SINCE OBS > 7
            # ====================================================
            n_dos = 0

            if DSO:
                mask = (
                    pd.to_numeric(
                        df["Date of Last Satellite Observation"],
                        errors="coerce"
                    ) > DOS_threshold
                )

                n_dos = int(mask.sum())
                total_dos_edits += n_dos

                df.loc[mask, "Basin"] = (
                    df.loc[mask, "Basin"].astype(str) + "‡"
                )

            # PRINT COUNTS FOR THIS CSV
            print(f"\n{filename}")
            print(f"  SWE edits: {n_swe}")
            print(f"  Avg edits: {n_avg}")
            print(f"  DOS edits: {n_dos}")

            # ====================================================
            # 6. STORE TABLE FOR DOMAIN GROUPING
            # ====================================================
            table_num = filename.split("_table")[-1].split(".")[0]
            table_num = table_num.rstrip("ab")

            final_domain = domain_tab[domain]

            grouped_tables[(final_domain, table_num)].append(df)

    # ============================================================
    # 7. COMBINE AND SAVE FINAL TABLES
    # ============================================================
    for (domain, table_num), dfs in grouped_tables.items():
        final_df = pd.concat(dfs, ignore_index=True)

        output_file = os.path.join(
            out_folder,
            f"{domain}_{rundate}_table{table_num}_{version}.csv"
        )

        date_header = [
            "" if col in ["Basin", "Elevation Band"]
            else formatted_date
            for col in final_df.columns
        ]

        with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
            import csv
            writer = csv.writer(f)
            writer.writerow(date_header)
            writer.writerow(final_df.columns)
            writer.writerows(final_df.itertuples(index=False, name=None))

        print(f"Saved: {output_file}")

    # TOTAL EDIT COUNTS
    print("\nWW PROVISIONAL EDIT TOTALS")
    print(f"  SWE edits: {total_swe_edits}")
    print(f"  Avg edits: {total_avg_edits}")
    print(f"  DOS edits: {total_dos_edits}")
    print(f"  Total: {total_swe_edits + total_avg_edits + total_dos_edits}")


def SNM_table_edits_provisional(rundate, out_folder, csv_path, swe_in_cap=400,
                               per_avg_cap=300, DOS_threshold=7, DSO=False, version: str = "provisional"):

    # ============================================================
    # 1. DATE FORMATTING
    # ============================================================
    date_obj = dt.strptime(rundate, "%Y%m%d")
    formatted_date = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"
    date_abrev = f"{date_obj.month}/{date_obj.day}"

    os.makedirs(out_folder, exist_ok=True)

    # EDIT TRACKERS
    total_swe_edits = 0
    total_avg_edits = 0
    total_dos_edits = 0

    # ============================================================
    # 2. FIND ALL SNM CSV FILES
    # ============================================================
    pattern = os.path.join(
        csv_path,
        f"SNM*_{rundate}_table*.csv"
    )

    csv_files = sorted([
        file for file in glob.glob(pattern)
        if not file.endswith("_raw.csv")
        and not file.endswith("_provisional.csv")
        and not file.endswith("_fsca_updated.csv")
    ])

    # ============================================================
    # 3. PROCESS EACH TABLE
    # ============================================================
    for file in csv_files:

        filename = os.path.basename(file)
        table_num = filename.split("_table")[-1].split(".")[0]

        df = pd.read_csv(
            file,
            header=1,
            keep_default_na=False
        )

        # ========================================================
        # 4. MASK SWE > 400
        # ========================================================
        mask = (
            pd.to_numeric(
                df["SWE (in)"],
                errors="coerce"
            ) > swe_in_cap
        )

        n_swe = int(mask.sum())
        total_swe_edits += n_swe

        df.loc[mask, ["SWE (in)", "Vol (AF)"]] = "-"

        # ========================================================
        # 5. CAP PERCENT AVERAGE > 300
        # ========================================================
        avg_col = f"%{date_abrev} Avg."
        n_avg = 0

        if avg_col in df.columns:
            mask = (
                pd.to_numeric(
                    df[avg_col],
                    errors="coerce"
                ) > per_avg_cap
            )

            n_avg = int(mask.sum())
            total_avg_edits += n_avg

            df.loc[mask, avg_col] = f">{per_avg_cap}†"

        # ========================================================
        # 6. APPEND DOUBLE DAGGER IF DAYS SINCE OBS > 7
        # ========================================================
        n_dos = 0

        if DSO and "Date of Last Satellite Observation" in df.columns:
            mask = (
                pd.to_numeric(
                    df["Date of Last Satellite Observation"],
                    errors="coerce"
                ) > DOS_threshold
            )

            n_dos = int(mask.sum())
            total_dos_edits += n_dos

            df.loc[mask, "Basin"] = (
                df.loc[mask, "Basin"].astype(str) + "‡"
            )

        # PRINT COUNTS FOR THIS CSV
        print(f"\n{filename}")
        print(f"  SWE edits: {n_swe}")
        print(f"  Avg edits: {n_avg}")
        print(f"  DOS edits: {n_dos}")

        # ========================================================
        # 7. SAVE PROVISIONAL TABLE
        # ========================================================
        output_file = os.path.join(
            out_folder,
            f"SNM_{rundate}_table{table_num}_{version}.csv"
        )

        with open(file, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            date_header = next(reader)

        with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(date_header)
            writer.writerow(df.columns)
            writer.writerows(df.itertuples(index=False, name=None))

        print(f"Saved: {output_file}")

    # TOTAL EDIT COUNTS
    print("\nSNM PROVISIONAL EDIT TOTALS")
    print(f"  SWE edits: {total_swe_edits}")
    print(f"  Avg edits: {total_avg_edits}")
    print(f"  DOS edits: {total_dos_edits}")
    print(f"  Total: {total_swe_edits + total_avg_edits + total_dos_edits}")

    return csv_files


def WW_table_edits_final(rundate, out_folder, csv_path, domain_list, swe_in_cap=400,
                         per_avg_cap=300, DOS_threshold=7, DSO=False):

    ## set new date structure
    date_obj = dt.strptime(rundate, "%Y%m%d")
    formatted_date = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"
    date_abrev = f"{date_obj.month}/{date_obj.day}"

    # create forUpload table
    os.makedirs(out_folder, exist_ok=True)
    domain_tab = {"0PNW0": "PNW", "INMT1": "INMT", "INMT2": "INMT", "NOCN0": "NOCN", "SOCN0": "SOCN"}
    grouped_tables = defaultdict(list)

    # EDIT TRACKERS
    total_swe_edits = 0
    total_avg_edits = 0
    total_dos_edits = 0

    for domain in domain_list:
        pattern = os.path.join(
            csv_path,
            f"{domain}_{rundate}_table*.csv"
        )

        csv_files = sorted([
            file for file in glob.glob(pattern)
            if not file.endswith("_raw.csv")
        ])

        for file in csv_files:

            filename = os.path.basename(file)
            table_num = filename.split("_table")[-1][:2]

            if table_num in ["01", "02", "03", "04"]:
                table_type = "summary"
            elif table_num in ["06", "07", "08", "09"]:
                table_type = "elevation"
            else:
                continue

            final_domain = domain_tab[domain]

            df = pd.read_csv(file, header=1, keep_default_na=False)

            # ====================================================
            # 3. MASK SWE > 400
            # ====================================================
            mask = (
                pd.to_numeric(
                    df["SWE (in)"],
                    errors="coerce"
                ) > swe_in_cap
            )

            n_swe = int(mask.sum())
            total_swe_edits += n_swe

            df.loc[mask, ["SWE (in)", "Vol (AF)"]] = "-"

            # ====================================================
            # 4. CAP PERCENT AVERAGE > 300
            # ====================================================
            avg_col = f"%{date_abrev} Avg."
            n_avg = 0

            if avg_col in df.columns:
                mask = (
                    pd.to_numeric(
                        df[avg_col],
                        errors="coerce"
                    ) > per_avg_cap
                )

                n_avg = int(mask.sum())
                total_avg_edits += n_avg

                df.loc[mask, avg_col] = f">{per_avg_cap}†"

            # ====================================================
            # 5. APPEND DOUBLE DAGGER FOR DAYS SINCE OBS > 7
            # ====================================================
            n_dos = 0

            if DSO:
                mask = (
                    pd.to_numeric(
                        df["Date of Last Satellite Observation"],
                        errors="coerce"
                    ) > DOS_threshold
                )

                n_dos = int(mask.sum())
                total_dos_edits += n_dos

                df.loc[mask, "Basin"] = (
                    df.loc[mask, "Basin"].astype(str) + "‡"
                )

            # PRINT COUNTS FOR THIS CSV
            print(f"\n{filename}")
            print(f"  SWE edits: {n_swe}")
            print(f"  Avg edits: {n_avg}")
            print(f"  DOS edits: {n_dos}")

            # ====================================================
            # 6. STORE TABLE FOR DOMAIN GROUPING
            # ====================================================
            table_num = filename.split("_table")[-1].split(".")[0]
            table_num = table_num.rstrip("ab")

            final_domain = domain_tab[domain]

            grouped_tables[(final_domain, table_num)].append(df)

    # ============================================================
    # 7. COMBINE AND SAVE FINAL TABLES
    # ============================================================
    for (domain, table_num), dfs in grouped_tables.items():
        final_df = pd.concat(dfs, ignore_index=True)

        output_file = os.path.join(
            out_folder,
            f"{domain}_{rundate}_table{table_num}_final.csv"
        )

        date_header = [
            "" if col in ["Basin", "Elevation Band"]
            else formatted_date
            for col in final_df.columns
        ]

        with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
            import csv
            writer = csv.writer(f)
            writer.writerow(date_header)
            writer.writerow(final_df.columns)
            writer.writerows(final_df.itertuples(index=False, name=None))

        print(f"Saved: {output_file}")

    # TOTAL EDIT COUNTS
    print("\nWW FINAL EDIT TOTALS")
    print(f"  SWE edits: {total_swe_edits}")
    print(f"  Avg edits: {total_avg_edits}")
    print(f"  DOS edits: {total_dos_edits}")
    print(f"  Total: {total_swe_edits + total_avg_edits + total_dos_edits}")


def SNM_table_edits_final(rundate, out_folder, csv_path, swe_in_cap=400,
                          per_avg_cap=300, DOS_threshold=7, DSO=False):

    # ============================================================
    # 1. DATE FORMATTING
    # ============================================================
    date_obj = dt.strptime(rundate, "%Y%m%d")
    formatted_date = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"
    date_abrev = f"{date_obj.month}/{date_obj.day}"

    os.makedirs(out_folder, exist_ok=True)

    # EDIT TRACKERS
    total_swe_edits = 0
    total_avg_edits = 0
    total_dos_edits = 0

    # ============================================================
    # 2. FIND ALL SNM CSV FILES
    # ============================================================
    pattern = os.path.join(
        csv_path,
        f"SNM*_{rundate}_table*.csv"
    )

    csv_files = sorted([
        file for file in glob.glob(pattern)
        if not file.endswith("_raw.csv")
        and not file.endswith("_provisional.csv")
        and not file.endswith("_fsca_updated.csv"
        )
    ])

    # ============================================================
    # 3. PROCESS EACH TABLE
    # ============================================================
    for file in csv_files:

        filename = os.path.basename(file)
        table_num = filename.split("_table")[-1].split(".")[0]

        df = pd.read_csv(
            file,
            header=1,
            keep_default_na=False
        )

        # ========================================================
        # 4. MASK SWE > 400
        # ========================================================
        mask = (
            pd.to_numeric(
                df["SWE (in)"],
                errors="coerce"
            ) > swe_in_cap
        )

        n_swe = int(mask.sum())
        total_swe_edits += n_swe

        df.loc[mask, ["SWE (in)", "Vol (AF)"]] = "-"

        # ========================================================
        # 5. CAP PERCENT AVERAGE > 300
        # ========================================================
        avg_col = f"%{date_abrev} Avg."
        n_avg = 0

        if avg_col in df.columns:
            mask = (
                pd.to_numeric(
                    df[avg_col],
                    errors="coerce"
                ) > per_avg_cap
            )

            n_avg = int(mask.sum())
            total_avg_edits += n_avg

            df.loc[mask, avg_col] = f">{per_avg_cap}†"

        # ========================================================
        # 6. APPEND DOUBLE DAGGER IF DAYS SINCE OBS > 7
        # ========================================================
        n_dos = 0

        if DSO and "Date of Last Satellite Observation" in df.columns:
            mask = (
                pd.to_numeric(
                    df["Date of Last Satellite Observation"],
                    errors="coerce"
                ) > DOS_threshold
            )

            n_dos = int(mask.sum())
            total_dos_edits += n_dos

            df.loc[mask, "Basin"] = (
                df.loc[mask, "Basin"].astype(str) + "‡"
            )

        # PRINT COUNTS FOR THIS CSV
        print(f"\n{filename}")
        print(f"  SWE edits: {n_swe}")
        print(f"  Avg edits: {n_avg}")
        print(f"  DOS edits: {n_dos}")

        # ========================================================
        # 7. SAVE FINAL TABLE
        # ========================================================
        output_file = os.path.join(
            out_folder,
            f"SNM_{rundate}_table{table_num}_final.csv"
        )

        with open(file, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            date_header = next(reader)

        with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(date_header)
            writer.writerow(df.columns)
            writer.writerows(df.itertuples(index=False, name=None))

        print(f"Saved: {output_file}")

    # TOTAL EDIT COUNTS
    print("\nSNM FINAL EDIT TOTALS")
    print(f"  SWE edits: {total_swe_edits}")
    print(f"  Avg edits: {total_avg_edits}")
    print(f"  DOS edits: {total_dos_edits}")
    print(f"  Total: {total_swe_edits + total_avg_edits + total_dos_edits}")

    return csv_files

"""
WW_ASO_biasCorr_basins = []
SNM_ASO_biasCorr_basins = []
WW_tables_for_report_provisional(rundate=rundate, modelRunName=WW_model_run, averageRunName=WW_model_run, results_workspace=WW_results_workspace + f"1_provisional/{rundate}_results/",
                         reports_workspace=WW_reports_workspace + f"00_provisional_tables/{rundate}/", aso_bc_basins=WW_ASO_biasCorr_basins, aso_symbol = aso_symbol,
                        surveys_use=False, survey_date=survey_date, DSO = True)

SNM_tables_for_report_provisional(rundate=rundate, modelRunName=SNM_model_run, averageRunName=SNM_model_run, results_workspace=SNM_results_workspace + f"1_provisional/{rundate}_results/",
                      reports_workspace=SNM_reports_workspace + f"00_provisional_tables/{rundate}/", aso_bc_basins=SNM_ASO_biasCorr_basins,
                      aso_symbol= aso_symbol, surveys_use=False, survey_date=survey_date, DSO=True)

WW_table_edits_provisional(rundate=rundate,out_folder=f"{WW_reports_workspace}/00_provisional_tables/",csv_path=f"{WW_reports_workspace}/00_provisional_tables/{rundate}/{WW_model_run}/Tables/",domain_list=table_domain_list,swe_in_cap=400,per_avg_cap=300,DOS_threshold=7,DSO=True)

SNM_table_edits_provisional(rundate=rundate, out_folder=f"{SNM_reports_workspace}/00_provisional_tables/", csv_path=f"{SNM_reports_workspace}/00_provisional_tables/{rundate}/{WW_model_run}/Tables/", swe_in_cap=400, per_avg_cap=300, DOS_threshold=7, DSO=True)
"""
# WW_tables_for_report_final(rundate=rundate, modelRunName=WW_model_run, averageRunName=WW_model_run, results_workspace=WW_results_workspace + f"1_final/{rundate}_results/",
#                          reports_workspace=WW_reports_workspace + f"00_final_tables/{rundate}/", aso_bc_basins=WW_ASO_biasCorr_basins, aso_symbol = aso_symbol,
#                         surveys_use=False, survey_date=survey_date, DSO = True)
#
# SNM_tables_for_report_final(rundate=rundate, modelRunName=SNM_model_run, averageRunName=SNM_model_run, results_workspace=SNM_results_workspace + f"1_final/{rundate}_results/",
#                       reports_workspace=SNM_reports_workspace + f"00_final_tables/{rundate}/", aso_bc_basins=SNM_ASO_biasCorr_basins,
#                       aso_symbol= aso_symbol, surveys_use=False, survey_date=survey_date, DSO=True)

# WW_table_edits_final(rundate=rundate,out_folder=f"{WW_reports_workspace}/00_final_tables/",csv_path=f"{WW_reports_workspace}/00_final_tables/{rundate}/{WW_model_run}/Tables/",domain_list=table_domain_list,swe_in_cap=400,per_avg_cap=300,DOS_threshold=7,DSO=True)
# #
# SNM_table_edits_final(rundate=rundate, out_folder=f"{SNM_reports_workspace}/00_final_tables/", csv_path=f"{SNM_reports_workspace}/00_final_tables/{rundate}/{WW_model_run}/Tables/", swe_in_cap=400, per_avg_cap=300, DOS_threshold=7, DSO=True)

def create_provisional_tables(date: int, cfg: Config, version: str = "provisional", model_run: str = "RT_CanAdj_rcn_woCCR_nofscamskSens"):
    date_s = str(date)
    WW_ASO_biasCorr_basins = []
    SNM_ASO_biasCorr_basins = []

    if version in ["fsca_updated", "final"]:
        fsca_version = "final"
    else: # "provisional"
        fsca_version = "first"

    # Reports workspaces
    ww_reports_workspace = cfg.ww_reports_workspace.format(year=get_water_year(date))
    snm_reports_workspace = cfg.snm_reports_workspace.format(year=get_water_year(date))

    # Results workspaces
    ww_results_workspace = f"{cfg.ww_results_workspace}/1_{version}/{date_s}_results/"
    snm_results_workspace = f"{cfg.snm_results_workspace}/1_{version}/{date_s}_results/"

    # Get updated domain list
    apply_domain_log(date=date, cfg=cfg, version=version)

    # Run SNODAS processing if it has not been done so already
    if "SNM" in cfg.domain_list and not os.path.exists(f"{snm_results_workspace}/SNODAS/{date}_band_SNODAS_swe_table.csv"):
        snodas_processing(date=date, domain="SNM", model_woCCR=model_run, cfg=cfg, version=version)

    if version in ["provisional","fsca_updated"]:
        WW_tables_for_report_provisional(rundate=date_s, modelRunName=model_run, averageRunName=model_run,
                                         results_workspace=ww_results_workspace,
                                         reports_workspace=ww_reports_workspace + f"00_provisional_tables/{date_s}/",
                                         aso_bc_basins=WW_ASO_biasCorr_basins, aso_symbol=aso_symbol,
                                         surveys_use=False, survey_date=survey_date, DSO=True, fsca_version=fsca_version)

        if "SNM" in cfg.domain_list:
            SNM_tables_for_report_provisional(rundate=date_s, modelRunName=model_run, averageRunName=model_run,
                                          results_workspace=snm_results_workspace,
                                          reports_workspace=snm_reports_workspace + f"00_provisional_tables/{date_s}/",
                                          aso_bc_basins=SNM_ASO_biasCorr_basins,
                                          aso_symbol=aso_symbol, surveys_use=False, survey_date=survey_date, DSO=True,
                                          fsca_version=fsca_version)

        WW_table_edits_provisional(rundate=date_s, out_folder=f"{ww_reports_workspace}/00_provisional_tables/",
                                   csv_path=f"{ww_reports_workspace}/00_provisional_tables/{date_s}/{model_run}/Tables/",
                                   domain_list=table_domain_list, swe_in_cap=400, per_avg_cap=300, DOS_threshold=7,
                                   DSO=True, version=version)

        if "SNM" in cfg.domain_list:
            SNM_table_edits_provisional(rundate=date_s, out_folder=f"{snm_reports_workspace}/00_provisional_tables/",
                                    csv_path=f"{snm_reports_workspace}/00_provisional_tables/{date_s}/{model_run}/Tables/",
                                    swe_in_cap=400, per_avg_cap=300, DOS_threshold=7, DSO=True, version=version)
    else:
        # TODO: Call _final functions
        raise Exception("Final tables not yet supported. Add calls to _final functions.")

