import xarray as xr
import os
import scipy.stats as stats
import numpy as np
from functools import partial
import pandas as pd


def retrieve_era5_data(era5_path, varnames=['swvl1', 'swvl2', 'swvl3', 'swvl4']):
    # Load era5 data, lazily with xarray if the file is too large
    size = os.path.getsize(era5_path)/10000000
    if size < 500:        
        era5_land_data = xr.open_dataset(era5_path)
    else:                   
        era5_land_data = xr.open_dataset(era5_path, chunks='auto')
    
    era5_land_data = era5_land_data[varnames]
    return era5_land_data

def calculate_soil_depth_weighted(soil_data, layers_to_include = [1, 2, 3], depth_weighted_varname = '1m_swvl_depth_weighted'):
    # Define soil layer depths in meters
    layer_weights = {
        1: 7,   # Layer 1: 0-7 cm
        2: 21,   # Layer 2: 7-28 cm
        3: 72,   # Layer 3: 28-100 cm
        4: 189    # Layer 4: 100-289 cm (not included in weighting)
    }
    
    # Calculate total depth for the included layers
    total_depth = sum(layer_weights[layer] for layer in layers_to_include)
    
    # Calculate weighted soil moisture, with variable named as specified by depth_weighted_varnmae
    soil_data[depth_weighted_varname] = sum(soil_data[f'swvl{layer}'] * layer_weights[layer] for layer in layers_to_include) / total_depth
    
    return soil_data

# Function to fit gamma distribution params to a daily time series
def param_fit_gamma(values, method="MLE", floc=True):
    try:
        values = values.data.clip(min=0)  # Ensure all values are non-negative  
        p_zero=values[values==0].shape[0]/values.shape[0]
        values = values[values!=0]
        if values.shape[0]<4 or p_zero==1:
            return xr.Dataset({'shape': ([], np.nan),
                               'loc': ([], np.nan),
                               'scale': ([], np.nan),
                               'p_zero': ([], np.nan)})
        elif all(np.isnan(values)) or np.all(values == values[0]):
            # print("hi4")
            return xr.Dataset({'shape': ([], np.nan),
                               'loc': ([], np.nan),
                               'scale': ([], np.nan),
                               'p_zero': ([], np.nan)})
        else:
            if method == "MLE":
                if floc:
                    params=stats.gamma.fit(values[~np.isnan(values)], method=method, floc=0)
                else:
                    params=stats.gamma.fit(values[~np.isnan(values)], method=method)#, floc=0)
            else:
                if floc:
                    params=stats.gamma.fit(values[~np.isnan(values)], method=method, floc=0)
                else:
                    params=stats.gamma.fit(values[~np.isnan(values)], method=method)#, floc=0)
            return xr.Dataset({'shape': ([], params[0]),
                               'loc': ([], params[1]),
                               'scale': ([], params[2]),
                               'p_zero': ([], p_zero)})
    except:
        return xr.Dataset({'shape': ([], np.nan),
                           'loc': ([], np.nan),
                           'scale': ([], np.nan),
                           'p_zero': ([], np.nan)})

def values_to_index(values, shape, loc, scale, p_zero):
    # if p_zero > 0:
        # print(p_zero)
    values=values.clip(min=0)
    try:
        cdf = stats.gamma.cdf(values, shape, loc, scale)
    except:
        cdf = np.full(len(values), np.nan)

    f_p = p_zero + (1 - p_zero) * cdf
    # if p_zero > 0:
        # print(f_p)
    try:
        score = stats.norm.ppf(f_p)
    except:
        score = np.full(len(values), np.nan)
    return score

def calculate_monthly_drought_index(monthlyData, accumulationPeriod, varName, timeIndex = 'valid_time', method='MLE', calibration_start_year="1951", calibration_end_year="2023"):
    if(accumulationPeriod>1):
        monthlyData = monthlyData.sortby(timeIndex)[varName].rolling(**{timeIndex: accumulationPeriod}, center=False).sum()
    else:
        monthlyData = monthlyData.sortby(timeIndex)[varName]
    print("data rolled")
    # monthlyData = monthlyData.sel(time=monthlyData[timeIndex].dt.month.isin(monthSelection))
    monthlyData = monthlyData.assign_coords(day=(timeIndex, monthlyData[timeIndex].dt.day.data),
                                            month=(timeIndex, monthlyData[timeIndex].dt.month.data),
                                            year=(timeIndex, monthlyData[timeIndex].dt.year.data))
    monthlyData = monthlyData.set_index(**{timeIndex: ('month', 'day', 'year')}).unstack(timeIndex)
    print("getting params")
    param_fit_partial = partial(param_fit_gamma, method=method)
    # print(np.unique(monthlyData.sel(year=slice(calibration_start_year, calibration_end_year)).year.values))
    param_set = monthlyData.sel(year=slice(calibration_start_year, calibration_end_year)).stack(month_day_lat_lon=('month', 'day', 'latitude', 'longitude')).groupby('month_day_lat_lon').map(param_fit_partial).unstack('month_day_lat_lon')
    monthlyData, param_set  = xr.align(monthlyData, param_set)
    print("params got")
    # print(param_set)
    zscore_calc = xr.apply_ufunc(
        values_to_index,  # The function to apply
        monthlyData,  # The precipitation data
        param_set.shape,
        param_set['loc'],
        param_set.scale,
        param_set.p_zero,
        vectorize=True,  # Apply the function element-wise
        input_core_dims=[['year'], [], [], [], []],  # Don't broadcast the month dimension from params
        output_core_dims=[['year']],  # The core dimensions for the output
        output_dtypes=[float],  # The output data type
    )
    print("ufunc applied")
    zscore_calc = zscore_calc.stack(**{timeIndex:['year', 'month', 'day']})
    # Create a time coordinate from the stacked components
    time_coord = pd.to_datetime(dict(
        year=zscore_calc['year'].values,
        month=zscore_calc['month'].values,
        day=zscore_calc['day'].values),
        errors='coerce'  # Handle invalid dates
    )
    zscore_calc = zscore_calc.drop_vars({'month', 'day', 'year', timeIndex})
    zscore_calc = zscore_calc.assign_coords(**{timeIndex:(timeIndex, time_coord)})
    # zscore_calc = zscore_calc.dropna(dim='time', how='any').sortby('time')
    zscore_calc = zscore_calc.where(zscore_calc[timeIndex].isnull() == False, drop=True)

    output_dir = "/Volumes/Data/NCEI_Drought_Indices/Unsplit_Files"
    filename = f"{output_dir}/ERA5-Land_SSMI_{accumulationPeriod}-months_gamma_cali_{calibration_start_year}-{calibration_end_year}.nc"
    zscore_calc.to_netcdf(filename)
    # return zscore_calc


if __name__ == "__main__":
    # data_path = "//wwa-data.colorado.edu/Data/NCEI_Drought_Indices/ERA5_Land_Data/Monthly/ERA5_Land_CONUS_soil_moisture_layers1-4.nc"
    data_path = "/Volumes/Data/NCEI_Drought_Indices/ERA5_Land_Data/Monthly/ERA5_Land_CONUS_soil_moisture_layers1-4.nc"
    soil_moisture = retrieve_era5_data(data_path, varnames=['swvl1', 'swvl2', 'swvl3', 'swvl4'])
    soil_moisture = calculate_soil_depth_weighted(soil_moisture, layers_to_include=[1, 2, 3], depth_weighted_varname='1m_swvl_depth_weighted')[['1m_swvl_depth_weighted']].load()
    for calibration_period in [('1990', '2020'), ('1951', '2023')]:
        print(calibration_period)
        for accumulationPeriod in [24]:
            print(accumulationPeriod)
            calculate_monthly_drought_index(soil_moisture, accumulationPeriod=accumulationPeriod, varName='1m_swvl_depth_weighted', timeIndex='valid_time', method='MLE', calibration_start_year=calibration_period[0], calibration_end_year=calibration_period[1])