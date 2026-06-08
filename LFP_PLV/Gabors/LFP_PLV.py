import os

import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage.filters import gaussian_filter
from pathlib import Path
import json
from IPython.display import display
from PIL import Image

from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache
from allensdk.brain_observatory.ecephys.ecephys_session import (
    EcephysSession, 
    removed_unused_stimulus_presentation_columns
)
from allensdk.brain_observatory.ecephys.visualization import plot_mean_waveforms, plot_spike_counts, raster_plot
from allensdk.brain_observatory.visualization import plot_running_speed
import random

from scipy.signal import butter, filtfilt, find_peaks

from scipy.stats import pearsonr
from scipy.stats import ttest_rel
from scipy.stats import wilcoxon
from scipy.interpolate import interp1d
import pickle
from scipy.signal import butter, sosfiltfilt
import scipy.signal as signal

output_dir = '../../media/elements/toktam/ecephys_cache_dir/'
manifest_path = os.path.join(output_dir, "manifest.json")
cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)

sessions = cache.get_session_table()

##############################################   Gabor


fs = 1000  # Sampling frequency in Hz
duration = 250  # Duration in seconds
t = np.arange(0, duration, 1)



import mplcursors

def phase_locking_significance_randomization_LPF_phases_single_trial(troughs_flat,trough_times,sampling_rate, f0_values, n_randomizations=10):
    
    phases = lfp_phases_averaged[troughs_flat]
    print(np.angle(np.sum(np.exp(1j * phases)) / len(phases)))
    
    plv_LFP_averaged_all = np.abs(np.sum(np.exp(1j * phases)) / len(phases))
    
    
    plv_LFP_all_trials = []
    for lfp_phase in List_lfp_phases:
        phases = lfp_phase[troughs_flat]
        plv_LFP = np.abs(np.sum(np.exp(1j * phases)) / len(phases))
        plv_LFP_all_trials.append(plv_LFP)
    print(np.median(np.array(plv_LFP_all_trials),axis = 0))
    
    plv_LFP_all_trials_random  = []
    for lfp_phase in List_lfp_phases:
        random_times = random.choices(np.arange(0, 250, 1).tolist(), k =len(troughs_flat))
#         phases_list = 2 * np.pi *50 * np.arange(0, 0.250, 0.001)
#         phases = phases_list[random_times]
        phases = lfp_phase[random_times]
        plv_LFP = np.abs(np.sum(np.exp(1j * phases)) / len(phases))
        plv_LFP_all_trials_random.append(plv_LFP)
    
    return plv_LFP_all_trials, plv_LFP_all_trials_random , plv_LFP_averaged_all

def phase_locking_significance_randomization_LPF_phases(troughs_flat,trough_times,sampling_rate, f0_values, n_randomizations=10):
    
    phases = lfp_phases[troughs_flat]
    plv_LFP = np.abs(np.sum(np.exp(1j * phases)) / len(phases))
    
    
    observed_plv_values = []
    for f0 in f0_values:
        
        
        phases = 2 * np.pi * f0 * trough_times
        plv = np.abs(np.sum(np.exp(1j * phases)) / len(phases))
        observed_plv_values.append(plv)

    randomized_plv_values = np.zeros((n_randomizations, len(f0_values)))

    for i in range(n_randomizations):
        random_times = random.choices(np.arange(0, 0.251, 0.001).tolist(), k =len(trough_times))
        random_times = np.array([round(val, 3) for val in random_times])
        for j, f0 in enumerate(f0_values):
            phases = 2 * np.pi * f0 * random_times
            randomized_plv_values[i, j] = np.abs(np.sum(np.exp(1j * phases)) / len(phases))
    p_values = np.mean(observed_plv_values < randomized_plv_values, axis = 0)
    
    rejected, corrected_p_values = fdrcorrection(p_values, alpha=0.05)

    return observed_plv_values, randomized_plv_values , rejected , plv_LFP

# Main function to compute PLV and plot results
def phase_locking_macroscopic_troughs_with_randomization(pr,freq_band):
    fs = 1000  # Sampling frequency
    #cutoff = 30  # Low-pass filter cutoff frequency
    f0_values = np.linspace(1, 100, 100)  # Frequencies from 1 Hz to 50 Hz
    sampling_rate = 1000  # 2 ms resolution
    troughs_data = []  # List to store trough times for each plot




    for i, (outer_key, inner_dict) in enumerate(results_right.items()):
        x_right = np.array(list(inner_dict.keys()))   # Multiply by 2 to adjust time scale
        y_right = np.array([val.item() if isinstance(val, np.ndarray) else val for val in inner_dict.values()])

        if outer_key != 0:
            inner_dict_left = results_left[outer_key]
            x_left = np.array(list(inner_dict_left.keys())) 
            y_left = np.array([val.item() if isinstance(val, np.ndarray) else val for val in inner_dict_left.values()])
            x_left_right = np.concatenate((x_left[::-1][:-1], x_right))
            y_left_right = np.concatenate((y_left[::-1][:-1], y_right))
        else:
            x_left_right = x_right
            y_left_right = y_right

        # Apply low-pass filtering
        lowcut, highcut = freq_band
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = signal.butter(4, [low, high], btype='band')
        y_filtered = signal.filtfilt(b, a, y_left_right)
        #y_filtered = y_left_right
        # Extract troughs (local minima)
        trough_indices, _ = find_peaks(-y_filtered,distance=fs//highcut, prominence=pr)
        troughs = [(x_left_right[idx], y_left_right[idx]) for idx in trough_indices]
        troughs_data.append(troughs)

    # Flatten the trough times
    troughs_flat = [t[0] for troughs in troughs_data for t in troughs]
#     print(f'troughs_flat: max {np.max(troughs_flat)} and min {np.min(troughs_flat)}')
    #print('troughs_flat',troughs_flat)
    trough_times = np.array(troughs_flat) / sampling_rate  # Convert time bins to seconds
#     print(f'trough_times: max {np.max(trough_times)} and min {np.min(trough_times)}')
    # Perform the randomization significance testing
    
    
    observed_plv_values, randomized_plv_values , rejected , plv_LFP = phase_locking_significance_randomization_LPF_phases(troughs_flat, trough_times, sampling_rate, f0_values)

    mean_randomized_plv = np.mean(randomized_plv_values, axis=0)
    std_randomized_plv = np.std(randomized_plv_values, axis=0)

    # Compute z-scores and p-values
    z_scores = (observed_plv_values - mean_randomized_plv) / std_randomized_plv
    p_values = 2 * (1 - norm.cdf(np.abs(z_scores)))  # Two-tailed p-value

    # Find significant frequencies (p < 0.05)
    alpha = 0.05
    significant_indices = np.where(p_values < alpha)[0]
    significant_values = p_values[significant_indices]
    #     for index, value in zip(significant_indices, significant_values):
    #         print(f"Index: {index}, Value: {value}")

    # Plot the observed PLV and the randomized PLV distribution
    plt.figure(figsize=(12, 8))
    plt.axhline(y=plv_LFP, color='cyan', linestyle='--', label='PLV_LFP',linewidth=4)
    # Plot the observed PLV
    plt.plot(f0_values, observed_plv_values, color='blue', marker='o', label='Observed PLV')

    # Plot the 5th-95th percentile of the randomized PLVs
    plt.fill_between(f0_values, np.percentile(randomized_plv_values, 5, axis=0), 
                     np.percentile(randomized_plv_values, 95, axis=0), color='gray', alpha=0.5, label='Randomized PLV (5th-95th Percentile)')

    # Highlight significant frequencies
    plt.scatter(np.array(f0_values)[rejected], np.array(observed_plv_values)[rejected],
                color='red', zorder=5, label='Significant Difference (FDR Rejected)')



    plt.xlabel('Frequency (Hz)',fontsize = 15)
    plt.ylabel('PLV',fontsize = 15)
    plt.title('Phase Locking Value (PLV) with Randomization Significance Testing',fontsize = 15)
    plt.legend()
#     plt.ylim(0,0.2)
    plt.xticks(fontsize = 15)
    plt.yticks(fontsize = 15)
    plt.grid(True)
    plt.show()

    return observed_plv_values, randomized_plv_values , rejected
        


def get_the_dict_result_sweeping_new_all_center_points(path,which):
    time_bins = list(range(0, 251, 1))
    step_size = 4
    exploring_points = np.concatenate(([0],np.arange(1,len(time_bins)-1)))
    results_center = {}
    
    if which == 'right':
        center_points =  list(range(0,len(time_bins)-1 , 1))
        for center in center_points:  
            path_e = os.path.join(path,f'test_error{center:03}.npy')
            results_center[center] = {}
            all_data_center = []
            for iteration in range(1,101):
                path_i = path_e.replace('/0001/','/'+f'{iteration:04}'+'/')
                if os.path.exists(path_i):
                    
                    data = np.load(path_i)
                    all_data_center.append(data)
            mean_data_over_trials = np.mean(all_data_center,axis = 0)
            for i , ep in enumerate(exploring_points):  
                if center+ep <= (len(time_bins)-2):
                    results_center[center][center+ep] = mean_data_over_trials[i]
                    
    if which == 'left':
        center_points =  list(range(1,len(time_bins)-1 , 1))
        for center in center_points:
            path_e = os.path.join(path,f'test_error{center:03}.npy')
            results_center[center] = {}
            all_data_center = []
            for iteration in range(1,101):
                path_i = path_e.replace('/0001/','/'+f'{iteration:04}'+'/')
                if os.path.exists(path_i):
                    
                    data = np.load(path_i)
                    all_data_center.append(data)

            mean_data_over_trials = np.mean(all_data_center,axis = 0)
            for i , ep in enumerate(exploring_points):  
                if  0 <= center-ep:
                    results_center[center][center-ep] =  mean_data_over_trials[i]
    

    return results_center


def encode_decode_position(List_of_positions):
    encode_pos = {}
    decode_pos = {}
    counter = 0 
    for pos in List_of_positions:
        encode_pos[pos] = counter
        decode_pos[counter] = pos
        counter +=1
    return encode_pos , decode_pos



def macroscopic_troughs(freq_band,results_right,results_left):
    fs = 1000  # Sampling frequency
    #cutoff = 30  # Low-pass filter cutoff frequency
    f0_values = np.linspace(1, 100, 100)  # Frequencies from 1 Hz to 50 Hz
    sampling_rate = 1000  # 2 ms resolution
    troughs_data = []  # List to store trough times for each plot




    for i, (outer_key, inner_dict) in enumerate(results_right.items()):
        x_right = np.array(list(inner_dict.keys()))   # Multiply by 2 to adjust time scale
        y_right = np.array([val.item() if isinstance(val, np.ndarray) else val for val in inner_dict.values()])

        if outer_key != 0:
            inner_dict_left = results_left[outer_key]
            x_left = np.array(list(inner_dict_left.keys())) 
            y_left = np.array([val.item() if isinstance(val, np.ndarray) else val for val in inner_dict_left.values()])
            x_left_right = np.concatenate((x_left[::-1][:-1], x_right))
            y_left_right = np.concatenate((y_left[::-1][:-1], y_right))
        else:
            x_left_right = x_right
            y_left_right = y_right

        # Apply low-pass filtering
        lowcut, highcut = freq_band
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = signal.butter(4, [low, high], btype='band')
        y_filtered = signal.filtfilt(b, a, y_left_right)
        #y_filtered = y_left_right
        # Extract troughs (local minima)
        trough_indices, _ = find_peaks(-y_filtered,distance=fs//highcut)
        troughs = [(x_left_right[idx], y_left_right[idx]) for idx in trough_indices]
        troughs_data.append(troughs)

    # Flatten the trough times
    troughs_flat = [t[0] for troughs in troughs_data for t in troughs]
    trough_times = np.array(troughs_flat) / sampling_rate  # Convert time bins to seconds
    return troughs_flat , trough_times

def load_class_accuracy(session_id,br,lbl):    
    path_to_load = f'./Optimization_problem/{session_id}/{br}/decoding_multiplexed_temporal_code_15_ms/'
    path_to_load = os.path.join(path_to_load,lbl)
    different_trials = []
    for i in range(90):
        euc_heat_map = []
        path_i = os.path.join(path_to_load,f'{i:02}')
        for t in range(250):
            path_t = os.path.join(path_i,f'{t:02}'+'_heatmap.npy')
            if os.path.exists(path_t) :
                distance = np.load(path_t)

                euc_heat_map.append(distance)

        if len(euc_heat_map)>0:
            different_trials.append(np.array(euc_heat_map))
    print('inside load_class_accuracy:',np.array(different_trials).shape)
    acc = np.mean(different_trials,axis = (0,1))
    return acc
import scipy.signal as signal

def compute_phases_from_LFP(lfp_signal, fs, freq_band):
    """
    Compute Phase Locking Value (PLV) for an LFP signal using phases extracted from the Hilbert transform.

    Parameters:
        lfp_signal (array): LFP signal to analyze.
        fs (float): Sampling frequency of the signal (Hz).
        freq_band (tuple): Frequency band for bandpass filtering (lowcut, highcut).
        reference_phases (array): Reference phases to compare with the LFP phases.

    Returns:
        float: The computed PLV value.
    """
    # Bandpass filter the signal
    lowcut, highcut = freq_band
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = signal.butter(4, [low, high], btype='band')
    filtered_signal = signal.filtfilt(b, a, lfp_signal)

    # Compute the Hilbert transform and extract instantaneous phase
    analytic_signal = signal.hilbert(filtered_signal)
    lfp_phases = np.angle(analytic_signal)

    return lfp_phases , filtered_signal

# import xarray as xr
# path = '../../media/elements/toktam/LFP_probes_data/757216464/769322745_alpha.nc'
# lfp_filt = xr.open_dataset(path)["lfp"]



# fs = 1000  # Sampling frequency in Hz
# duration = 250  # Duration in seconds
# # t = np.arange(0, duration, 1)


def compute_phases_of_LFP(filtered_signal):

    analytic_signal = signal.hilbert(filtered_signal)
    lfp_phases = np.angle(analytic_signal)

    return lfp_phases , filtered_signal

def statistical_significance_of_LFP_PLVs_combined_vs_shuffled_saved_probes(session_id,rf_stim_table,list_of_probe_ids,br,freq_band):
    session = cache.get_session_data(session_id)
    all_real_plv_LFP , all_shuffled_plv_LFP = [] , []

    
    order_labels = [f"{i}_{j}" for i in range(3) for j in range(3)]
    order_dirs   = [f"{lbl}_order_classes" for lbl in order_labels]
    
    for odir, lbl in zip(order_dirs, order_labels):
        
        splited_lbl = lbl.split('_')
        start_point = (int(splited_lbl[0]),int(splited_lbl[1]))
        
        lbl = f'{start_point[0]}_{start_point[1]}'
        print('start_point',start_point)
        List_of_positions = []
        for i in range(3):
            for j in range(3):
                List_of_positions.append((start_point[0]+i*3,start_point[1]+j*3))
        encode_pos , decode_pos = encode_decode_position(List_of_positions)

        presentation_ids = list(rf_stim_table[rf_stim_table['Position'].isin(List_of_positions)].index)

        presentation_times  = rf_stim_table.loc[presentation_ids, 'start_time'].values


        presentation_times  = rf_stim_table.loc[presentation_ids, 'start_time'].values

        trial_window = np.arange(0, 0.250, 1/1000)
        # print('trial_window',trial_window)
        time_selection = np.concatenate([trial_window + t for t in presentation_times])
        # print('time_selection' ,time_selection)
        # print('presentation_times: ',presentation_times)
        inds = pd.MultiIndex.from_product((list(presentation_ids), trial_window), 
                                          names=('presentation_id', 'time_from_presentation_onset'))


        all_LFP = []
        for probe_id in list_of_probe_ids:

            # selecting LFP corresponding to the probe
#             print('freq_band_name: ',freq_band_names[ifb])
            path = f'../../media/elements/toktam/LFP_probes_data/{session_id}/{probe_id}_{freq_band_names[ifb]}.nc'
            lfp = xr.open_dataset(path)["lfp"]
            # filtering
#             fs_lfp = 1 / np.median(np.diff(lfp.time.values))
#             sos = butter(4, freq_band, btype="bandpass", fs=fs_lfp, output="sos")

#             # filter along time axis
#             x_filt = sosfiltfilt(sos, lfp.data, axis=lfp.get_axis_num("time"))

#             # wrap back into xarray (same shape, same coords)
#             lfp_filt = xr.DataArray(
#                 x_filt,
#                 dims=lfp.dims,
#                 coords=lfp.coords,
#                 attrs=lfp.attrs
#             )
            channel_ids = []
#             print(session.probes.loc[probe_id].description)
            regions = list(session.channels[session.channels.probe_id == probe_id].ecephys_structure_acronym.unique())

            # Filter to keep only regions in visual_vector
            regions_in_visual = [r for r in regions if r in brain_regions_list]
            if len(regions_in_visual) > 0:





                # Selecting the portion of the data corresponding to the gabor stimulus
                ds = lfp.sel(time = time_selection, method='nearest').to_dataset(name = 'aligned_lfp')
                ds = ds.assign(time=inds).unstack('time')
                aligned_lfp = ds['aligned_lfp']

                #now it's time to select the channels
                for Br in regions_in_visual:
#                     print('Br',Br)
                    units_of_interest = session.units[(session.units.ecephys_structure_acronym.str.find(Br) > -1)]
                    len(units_of_interest)
                    channel_ids = []
                    for u_id in  units_of_interest.index.values:
                        channel_index = units_of_interest.loc[u_id].probe_channel_number
                        channel_id = session.channels[(session.channels.probe_channel_number == channel_index)].index.values[0]

                        channel_ids.append(channel_id)

                unique_channel_ids = list(set(channel_ids))
                #print('unique_channel_ids: ', len(unique_channel_ids))

                lfp_data = aligned_lfp.sel(channel = unique_channel_ids, method='nearest')
                #filtering
#                 old_t = np.arange(lfp_data.shape[2]) / 1250  # original time vector
#                 new_t = np.arange(0, old_t[-1], 0.002)  # target time vector (2 ms step)


#                 # Interpolate each channel
#                 interp_func = interp1d(old_t, np.array(lfp_data), axis=2, kind='linear',bounds_error=False, fill_value="extrapolate")
#                 lfp_resampled = interp_func(new_t)  # shape: (new_time, 38)


#                 print('lfp_data',np.array(lfp_data).shape)
                all_LFP.extend(np.array(lfp_data))
        mean_lfp = np.mean(all_LFP, axis=(0, 1))
#         print('mean_lfp',mean_lfp)
        lfp_phases , filtered_signal = compute_phases_of_LFP(mean_lfp)
#         print('lfp_phases',lfp_phases)
        
        
        
        for variant in ["GPU_sweeping_merging_best_model_Saved_random_variables", "CPU_sweeping_merging_best_model_Saved_random_variables"]:
            base_real = (
                f"./Optimization_problem/{session_id}/{br}/"
                f"{variant}/{odir}/"
                )
#             base_real = os.path.join(f"../Optimization_problem/{session_id}/{br}/", variant, odir)
            if os.path.exists(base_real):
                break
        else:
            continue

        dir_right = os.path.join(base_real, "right")
        path_Rl   = os.path.join(dir_right, "Rl.pkl")
        path_Rr   = os.path.join(dir_right, "Rr.pkl")

        if os.path.isfile(path_Rl) and os.path.isfile(path_Rr):
#         if abc == 4:
            with open(path_Rl, "rb") as f:
                Rl = pickle.load(f)
            with open(path_Rr, "rb") as f:
                Rr = pickle.load(f)
        else:
            # 2) load right & left, then get all_troughs
            Rr, Rl = get_the_dict_result_sweeping_new_all_center_points_Right(
                os.path.join(dir_right, "0001/"), "right", 101
            )

            os.makedirs(dir_right, exist_ok=True)
            with open(path_Rl, "wb") as f:
                pickle.dump(Rl, f, protocol=pickle.HIGHEST_PROTOCOL)
            with open(path_Rr, "wb") as f:
                pickle.dump(Rr, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        
        
        
        
        
        troughs_flat , trough_times = macroscopic_troughs(freq_band_troughs,Rr,Rl)  

        phases = lfp_phases[troughs_flat]
#         print('phases',phases)
        real_plv_LFP = np.abs(np.sum(np.exp(1j * phases)) / len(phases))
        all_real_plv_LFP.append(real_plv_LFP)



        

        
        for variant in ["GPU_sweeping_merging_best_model_Saved_random_variables_Shuffled", "CPU_sweeping_merging_best_model_Saved_random_variables_Shuffled"]:
            base_shuf = (
                f"./Optimization_problem/{session_id}/{br}/"
                f"{variant}/{odir}/"
                )
#             base_real = os.path.join(f"../Optimization_problem/{session_id}/{br}/", variant, odir)
            if os.path.exists(base_shuf):
                break
        else:
            continue

        dir_right_shuf = os.path.join(base_shuf, "right")
        path_Sl = os.path.join(dir_right_shuf, "Sl.pkl")
        path_Sr = os.path.join(dir_right_shuf, "Sr.pkl")

        if os.path.isfile(path_Sl) and os.path.isfile(path_Sr):
#         if abc == 4:
            with open(path_Sl, "rb") as f:
                Sl = pickle.load(f)
            with open(path_Sr, "rb") as f:
                Sr = pickle.load(f)
        else:
            # 2) load right & left, then get all_troughs
            Sr, Sl = get_the_dict_result_sweeping_new_all_center_points_Right(
                os.path.join(dir_right_shuf, "0001/"), "right", 101
            )

            os.makedirs(dir_right_shuf, exist_ok=True)
            with open(path_Sl, "wb") as f:
                pickle.dump(Sl, f, protocol=pickle.HIGHEST_PROTOCOL)
            with open(path_Sr, "wb") as f:
                pickle.dump(Sr, f, protocol=pickle.HIGHEST_PROTOCOL)
                
                
        S_troughs_flat , _ = macroscopic_troughs(freq_band_troughs,Sr,Sl) 
        phases = lfp_phases[S_troughs_flat]

        
        # random_times = random.choices(np.arange(0, 250, 1).tolist(), k =len(troughs_flat))
        # phases = lfp_phases[random_times]
        shuffled_plv_LFP = np.abs(np.sum(np.exp(1j * phases)) / len(phases))
        all_shuffled_plv_LFP.append(shuffled_plv_LFP)
        
    return all_real_plv_LFP , all_shuffled_plv_LFP



def LFP_PLV_region_saved_probes(br,freq_band):
    All_real , All_shuffled = [] , []
    for session_id in session_id_list:
        print('session_id',session_id)
        session = cache.get_session_data(session_id)
        rf_stim_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'gabors']  
        rf_stim_table['stimulus_presentation_id'] = rf_stim_table.index.values
        rf_stim_table['Position'] = list(zip(rf_stim_table['x_position'], rf_stim_table['y_position']))
        rf_stim_table['Position'] = [((rf_stim_table['Position'].iloc[i][0]+40)/10, (rf_stim_table['Position'].iloc[i][1]+40)/10) for  i in range(len(rf_stim_table['Position']))]
        List_of_positions = list(np.sort(rf_stim_table.Position.unique()))
        grouped_by_Position = rf_stim_table.groupby('Position')["stimulus_presentation_id"]



        list_of_probe_ids = dict_probe_LFP_all_sessions[session_id]

        real , shuffled  = statistical_significance_of_LFP_PLVs_combined_vs_shuffled_saved_probes(session_id,rf_stim_table,list_of_probe_ids,br,freq_band)
#         print('real',real)
#         print('shuffled',shuffled)
        np.save(os.path.join(out_dir,f"gabor_plv_real_{session_id}_{br}_{freq_band_names[ifb]}.npy"), real)
        np.save(os.path.join(out_dir,f"gabor_plv_shuffled_{session_id}_{br}_{freq_band_names[ifb]}.npy"), shuffled)
        All_real.extend(real)
        All_shuffled.extend(shuffled)

    stat, p = wilcoxon(All_real, All_shuffled, alternative='greater')
    np.save(os.path.join(out_dir,f"gabor_pvalue_{br}_{freq_band_names[ifb]}.npy"), p)
    print(f"Wilcoxon stat = {stat:.3f}, p = {p:.3e}")
    print(f" median:  real :{np.median(All_real)}, shuffled :{np.median(All_shuffled)} ")
    print(f" mean:  real :{np.mean(All_real)}, shuffled :{np.mean(All_shuffled)} ")


    # Compute means and SEMs
    means = [np.mean(All_real), np.mean(All_shuffled)]
    sems = [np.std(All_real) / np.sqrt(len(All_real)), np.std(All_shuffled) / np.sqrt(len(All_shuffled))]

    # Plot
    fig, ax = plt.subplots(figsize=(8,5))
    ax.bar([0, 1], means, yerr=sems, capsize=5, color=['C0', 'C1'], alpha=0.7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Real', 'Shuffled'])
    ax.set_ylabel('Correlation coefficient')

    # Draw lines connecting paired points
    for i in range(len(All_real)):
        ax.plot([0, 1], [All_real[i], All_shuffled[i]], 'k-', alpha=0.2)

    plt.title(f'Correlation comparison of LFP PLV across groups and mice\n {br} \n freq band = {freq_band} \nPaired  p = {p:.4f}')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"gabor_{br}_{freq_band_names[ifb]}.png"), dpi=300, bbox_inches="tight")
    plt.show()









###########################################################################################    save the probes
# session_id_list = [757216464,757970808,754312389,761418226,754829445 , 799864342,732592105,737581020,767871931]
# out_dir = '../../media/elements/toktam/LFP_probes_data/'
# freq_band_names = ['delta','theta','alpha','beta','alpha_beta','sub_gamma','gamma']
# for session_id in session_id_list:
#     print(session_id)
#     session = cache.get_session_data(session_id)
#     out_dir_session = os.path.join(out_dir, str(session_id))
#     os.makedirs(out_dir_session, exist_ok=True)

#     for probe_id in session.probes.index.values:

#         lfp = session.get_lfp(probe_id)
        
#         for i,freq_band in enumerate([(0.5, 4),(4, 8),(8,12),(12,30),(8,30),(0.5,30),(30,100)]):
#             fs_lfp = 1 / np.median(np.diff(lfp.time.values))
#             sos = butter(4, freq_band, btype="bandpass", fs=fs_lfp, output="sos")

#             # filter along time axis
#             x_filt = sosfiltfilt(sos, lfp.data, axis=lfp.get_axis_num("time"))

#             # wrap back into xarray (same shape, same coords)
#             lfp_filt = xr.DataArray(
#                 x_filt,
#                 dims=lfp.dims,
#                 coords=lfp.coords,
#                 attrs=lfp.attrs
#             )
#             path = os.path.join(out_dir_session, f"{probe_id}_{freq_band_names[i]}.nc")
#             lfp_filt.to_dataset(name="lfp").to_netcdf(path)
#############################################################################################

# out_dir = "LFP_Figures_shuffled_ratsers"
out_dir = "LFP_Figures_shuffled_ratsers_PLV_Vals"
freq_band_troughs = (1,30)
freq_band_names = ['delta','theta','alpha','beta','alpha_beta','sub_gamma','gamma']
freq_band_list= [(0.5, 4),(4, 8),(8,12),(12,30),(8,30),(0.5,30),(30,100)]
# # # +++++++++++++++++++++++++++++++++++++++++++++++++++++  HOV
session_id_list = [757216464,757970808,754312389,754829445 ,761418226, 799864342,767871931]

brain_regions_list = ['VISam', 'VISal', 'VISrl', 'VISmma','VISpm', 'VISl','VISli']
# brain_regions_list = ['VISp']
# brain_regions_list = ['LGd']
# brain_regions_list = ['DG','CA1','CA2','CA3','SUB']
dict_probe_LFP_all_sessions = {} 

for session_id in session_id_list:
    print(session_id)
    session = cache.get_session_data(session_id)
    list_of_probe_ids = []
    for probe_id in session.probes.index.values:
        # selecting LFP corresponding to the probe
        regions = list(session.channels[session.channels.probe_id == probe_id].ecephys_structure_acronym.unique())
        
        # Filter to keep only regions in visual_vector
        regions_in_visual = [r for r in regions if r in brain_regions_list]
        if len(regions_in_visual) > 0:
#             print(probe_id)
            list_of_probe_ids.append(probe_id)

    dict_probe_LFP_all_sessions[session_id] = list_of_probe_ids


 

freq_band_list= [(0.5, 4),(4, 8),(8,12),(12,30),(8,30),(0.5,30),(30,100)]
for ifb,Freq_Band in enumerate(freq_band_list):
    print('----- freq_band: ',Freq_Band) 
    LFP_PLV_region_saved_probes('All_Visuals',Freq_Band)
    # LFP_PLV_region_saved_probes('VISp',Freq_Band)
    # LFP_PLV_region_saved_probes('Thalamus',Freq_Band)
    # LFP_PLV_region_saved_probes('hippocampal',Freq_Band)

