import os
import time
import random
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import seaborn as sns
from numpy import linalg as LA
from numpy import unravel_index
from allensdk.brain_observatory.ecephys.ecephys_project_api.utilities import build_and_execute
from allensdk.brain_observatory.ecephys.ecephys_project_api.rma_engine import RmaEngine
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache
from allensdk.brain_observatory.ecephys.stimulus_analysis.receptive_field_mapping import ReceptiveFieldMapping
from numpy import linalg as LA
import math
from sklearn.neighbors import KernelDensity
from tqdm.auto import tqdm
import ast
import time
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.cluster import SpectralClustering
from sklearn.cluster import AgglomerativeClustering
from multiprocessing import Pool
from sklearn.neighbors import KernelDensity
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics.pairwise import cosine_similarity
import copy
from scipy.stats import pearsonr
from scipy.stats import ttest_ind
import multiprocessing
import pickle
import argparse
import os
from sklearn.model_selection import train_test_split
from scipy.spatial.distance import cosine, euclidean
from scipy.stats import wasserstein_distance
import sys
from scipy.signal import butter, filtfilt, find_peaks
import scipy.signal as signal
from scipy.stats import norm
from statsmodels.stats.multitest import fdrcorrection
from scipy.stats import gaussian_kde
import matplotlib.cm as cm

BASE_SEED = 100
def whole_brain_regions_check(brain_regions):
    br_regions = []
    for br in brain_regions:
        if br not in eligible_brain_regions:
            continue
        brain_region_units = session.units[session.units["ecephys_structure_acronym"] == br]
        spikes = session.presentationwise_spike_times(
            stimulus_presentation_ids=scene_presentations.index.values,
            unit_ids=brain_region_units.index.values[:]
        )

        if not spikes.empty:
            br_regions.append(br)
            
    return br_regions

# previously, we had brain regions just to POL
eligible_brain_regions = ['VISp','VISam', 'VISal', 'VISrl', 'VISmma','VISpm', 'VISl','CA1', 'CA2', 'CA3','SUB', 'ProS','DG','TH', 'LP', 'LGv', 'LGd', 'PP', 'PIL', 'MGv', 'PO', 'Eth', 'POL','APN','ZI'
,'VPL', 'IGL',' SGN', 'VPN', 'LD', 'POT','MRN', 'MB', 'NOT','PPT','OP','SCig']


def encode_all_units_seperating_region_random_not_RF_new(num_neurons):
    encoded_all_units = []
    for unitID in range(num_neurons):
        encoded_all_units.append( np.random.choice([-1, 1], size=D))
    return np.array(encoded_all_units)


def spikes_diff_brain_region(brain_regions):
    spikes = pd.DataFrame()
    for br in brain_regions:
        brain_region_units = session.units[session.units["ecephys_structure_acronym"] == br]

        spikes_br = session.presentationwise_spike_times(
            stimulus_presentation_ids=scene_presentations.index.values,
            unit_ids=brain_region_units.index.values[:]
        )
        if not spikes_br.empty:
#             print('this brain region in included: ',br)
            spikes = pd.concat([spikes, spikes_br], axis=0)

    return spikes

def encode_all_units_seperating_region_random_not_RF(brain_regions):
    encoded_all_units = []
    for br in brain_regions:
#         print("br",br)
        brain_region_units = session.units[session.units["ecephys_structure_acronym"] == br]
#         brain_region_HV = np.random.rand(D)
        brain_region_HV = np.random.choice([-1, 1], size=D)

        spikes_br = session.presentationwise_spike_times(
            stimulus_presentation_ids=scene_presentations.index.values,
            unit_ids=brain_region_units.index.values[:]
        )
        unit_IDs_br = list(spikes_br.unit_id.unique())
        
        for unitID in unit_IDs_br:
            #brain_region_HV *
            encoded_all_units.append( np.random.choice([-1, 1], size=D))
    print('encoded_all_units',np.array(encoded_all_units).shape)
    #np.squeeze(np.array(encoded_all_units), axis=1)
    return np.array(encoded_all_units)

def encode_spatially_all_stims_together(data_stims, encoded_all_units):
    
    neuron_spiked = encoded_all_units*L_spike.reshape(1,D)
    sum_encoded_units = np.matmul(np.transpose(data_stims,(0,2,1)), neuron_spiked)
    return sum_encoded_units

def Adaptive_training_gabor_efficient_matrix(Train_data,Test_data,epochs):    
#     random.shuffle(Test_data)
    Classes = np.zeros((num_classes,D))

    euc_dis_train = []
    euc_dis_test = []
    adaptive_training_matrix = np.zeros((num_classes,len(Train_data)))
    for epoch in tqdm(range(epochs), ascii=True,desc='training on epochs'):
        #print('Train_data',Train_data[0][1][0:5])
        for i in range(len(Train_data)):
            pos = Train_data[i][0]
            data = Train_data[i][1]
            pos = tuple(int(element) for element in pos)
            flat_pos = encode_pos[pos]
            
            similarity_scores = cosine_similarity(data.reshape(1, -1), Classes)
            similarity_scores = similarity_scores.flatten()
#             print('similarity_scores',similarity_scores)
            max_value = np.max(similarity_scores)
#             print('max_value',max_value)
            indices = np.where(similarity_scores == max_value)[0]
#             print('indices',indices)
            flat_predicted_pos = random.choice(indices)
#             print('flat_predicted_pos',flat_predicted_pos)
            tuple_predicted_pos = decode_pos[flat_predicted_pos]
#             print('tuple_predicted_pos',tuple_predicted_pos)
            delta_pos , delta_predicted_pos = similarity_scores[flat_pos] , max_value
#             print('delta_pos',delta_pos,'delta_predicted_pos',delta_predicted_pos)
#             print('Classes',Classes)
#             in_region = check_in_region(pos,tuple_predicted_pos)
            #eta_center/(epoch+1)
            Classes , adaptive_training_matrix = new_update_gabor_matrix(Classes,data,pos,flat_pos,tuple_predicted_pos,flat_predicted_pos,delta_pos, delta_predicted_pos ,eta_center/(epoch+1),adaptive_training_matrix,i)
        euclidean_dis_train, _ , _ = Test_model_efficient_gabor_new(Classes,Train_data)
        euclidean_dis_test , y_true_test,y_pred_test = Test_model_efficient_gabor_new(Classes,Test_data)
        euc_dis_test.append(np.mean(euclidean_dis_test))
        euc_dis_train.append(np.mean(euclidean_dis_train))
        
        
        print('** euclidean_dis_train : ',np.mean(euclidean_dis_train))
        print('++ euclidean_dis_test : ',np.mean(euclidean_dis_test))
    accuracy_grid_test = plot_heatmap_of_accuracy(y_true_test,y_pred_test)
    return euclidean_dis_train,euclidean_dis_test , adaptive_training_matrix ,accuracy_grid_test

def encode_decode_position(List_of_positions):
    encode_pos = {}
    decode_pos = {}
    counter = 0 
    for pos in List_of_positions:
        encode_pos[pos] = counter
        decode_pos[counter] = pos
        counter +=1
    return encode_pos , decode_pos

def new_update_gabor_matrix(Classes,data,pos,flat_pos,tuple_predicted_pos,flat_predicted_pos,delta_pos, delta_predicted_pos ,eta_center,adaptive_training_matrix,data_id):
    eta_region = eta_center /10
    if flat_pos == flat_predicted_pos:
        adaptive_training_matrix[flat_pos,data_id] += eta_center*(1 - delta_pos)
        Classes[flat_pos, :] += eta_center*(1 - delta_pos)*data
    else: # if we predict the class incorrectly

        adaptive_training_matrix[flat_pos,data_id] += eta_center*(delta_predicted_pos - delta_pos)
        Classes[flat_pos, :] += eta_center*( delta_predicted_pos - delta_pos)*data
        adaptive_training_matrix[flat_predicted_pos,data_id] -= eta_center*(delta_predicted_pos - delta_pos)
        Classes[flat_predicted_pos, :] -= eta_center*(delta_predicted_pos - delta_pos)*data       
    return Classes , adaptive_training_matrix


def Test_model_efficient_gabor_new(Classes,data):

    y_true_tuple = np.stack([row[0] for row in data])
#     print('y_true_tuple',y_true_tuple)
    y_true_flat = np.stack([encode_pos[row[0]] for row in data])
    rearrenged_data = np.transpose(np.stack([row[1] for row in data]))

    class_samples = np.matmul(Classes,rearrenged_data)
    class_norm = LA.norm(Classes,axis = 1).reshape(len(Classes),1)
    data_norm = LA.norm(rearrenged_data,axis = 0).reshape(1,rearrenged_data.shape[1])
    class_data_norm = np.matmul(class_norm,data_norm)
    similarity_all_data = class_samples/class_data_norm
    y_pred = np.argmax(similarity_all_data, axis=0)
    y_pred_tuple = [decode_pos[i] for i in y_pred]
#     print('y_pred',y_pred)

    euclidean_dis = np.linalg.norm(np.array(y_pred_tuple) - np.array(y_true_tuple), axis=1)

    return euclidean_dis , y_true_flat,y_pred

def plot_heatmap_of_accuracy(y_true_test,y_pred_test):
    
    accuracy_per_class = np.zeros(num_classes)

    # Loop over each class
    for class_id in range(num_classes):
        # Get indices where y_true equals class_id
        class_indices = (y_true_test == class_id)
#         print('class_indices',class_indices)
        # Get the number of correct predictions for this class
        correct_predictions = np.sum((y_true_test[class_indices] == y_pred_test[class_indices]))
#         print('correct_predictions',correct_predictions)
        # Total samples in the class
        total_samples = np.sum(class_indices)
#         print('total_samples',total_samples)
        # Calculate accuracy for the class
        if total_samples > 0:
            accuracy_per_class[class_id] = correct_predictions / total_samples
        else:
            accuracy_per_class[class_id] = 0  # In case there are no samples in the class



    accuracy_grid = np.zeros((9, 9))

    # Fill the grid with accuracy values for each class
    for class_id in range(num_classes):
        row, col = decode_pos[class_id]
        accuracy_grid[8-int(col),int(row)] = accuracy_per_class[class_id]

    # Plotting the heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(accuracy_grid, annot=True, fmt=".2f", cmap="coolwarm", cbar=False, square=True)
    plt.title("Heatmap of Class-wise Accuracy in 9x9 Grid Space")
    plt.xlabel("Grid Column")
    plt.ylabel("Grid Row")
    plt.show()
    return accuracy_grid

def encode_temporally_all_new(spatial_encoded_data,encoded_time_hypervector,outputs):
    spatial_temporal_encoded_data = np.sum(spatial_encoded_data * encoded_time_hypervector[np.newaxis,:,:], axis=1)
    encoded_data = np.array([(t,e)for t,e in zip(outputs,spatial_temporal_encoded_data)])
    return spatial_temporal_encoded_data, encoded_data 

def generate_random_time_hypervector_random_size_time_bins(time_bins):
    num_of_HV = len(time_bins)-1
    ID_random_HV = np.arange(num_of_HV)
    time_hypervectors = np.zeros((num_of_HV,D))
    time_hypervectors = generate_random_vecotor(time_hypervectors,ID_random_HV,D)
    return time_hypervectors

def generate_random_vecotor(time_hypervectors,ID_random_HV,D):
    for idx in ID_random_HV:
        time_hypervectors[idx] = np.random.randint(2, size=D)
    return time_hypervectors

def split_train_test(data,seed):
    train_data = []
    test_data = []
    for i in range(data.shape[0]):
        class_data = data[i]
        class_train, class_test = train_test_split(class_data, test_size=10,random_state=seed)

        # Append to train and test lists
        train_data.extend(class_train)
        test_data.extend(class_test)
        
    train_data = np.array(train_data)
    test_data = np.array(test_data)
    
    return np.array(train_data), np.array(test_data)

def Multiprocessing_whole_data(func_name,input_):


    with Pool(32) as p:
        Data  = []
        Train_outputs = []
        Test_outputs = []
        results = p.imap(func_name, input_)
        for  data , train_outputs, test_outputs in results:
            Data.append(data) 
            Train_outputs.extend(train_outputs)
            Test_outputs.extend(test_outputs)
    return np.array(Data) , np.array(Train_outputs) , np.array(Test_outputs)

def preparing_raw_data_extended_version_whole_data(pos):
    K_test = 10
    K_train = 35

    list_of_stim_same_pos = list(grouped_by_Position.get_group(pos))
    if pos == pos_start:
        list_of_stim_same_pos.remove(1)
        Test_outputs = [pos]*(K_test)
        Train_outputs = [pos]*(K_train-1)
    elif pos == pos_end:
        list_of_stim_same_pos.remove(3645)
        Test_outputs = [pos]*(K_test)
        Train_outputs = [pos]*(K_train-1)
    else:
        Test_outputs = [pos]*K_test
        Train_outputs = [pos]*K_train

    data = [] #np.zeros((len(list_of_stim_same_pos),1))


    
    indx_lower_bound = int(lower_bound/bin_)
    indx_upper_bound = int(upper_bound/bin_)


    for stim in list_of_stim_same_pos:
        # Now I should assign 1 to units which in a specific time bin have spiked 
        
        info_unit_spike_next = spikes[spikes['stimulus_presentation_id']==stim+1]
        info_unit_spike_current = spikes[spikes['stimulus_presentation_id']==stim]
        info_unit_spike_previous = spikes[spikes['stimulus_presentation_id']==stim-1]
        
        spikes_table_next = spikes_bins_table(info_unit_spike_next,time_bins[:indx_upper_bound+1],unit_IDs)
        spikes_table_current = spikes_bins_table(info_unit_spike_current,time_bins,unit_IDs)
        spikes_table_previous = spikes_bins_table(info_unit_spike_previous,time_bins[-indx_lower_bound-1:],unit_IDs)
        
        spikes_table_all = pd.concat([spikes_table_previous, spikes_table_current, spikes_table_next], axis=1)

        data.append(spikes_table_all.values.tolist())


    Data = np.array(data)

    return Data , Train_outputs , Test_outputs

def preparing_raw_data_whole_data(pos):
    K_test = 10
    K_train = 35

    list_of_stim_same_pos = list(grouped_by_Position.get_group(pos))

    Test_outputs = [pos]*K_test
    Train_outputs = [pos]*K_train

    data = [] #np.zeros((len(list_of_stim_same_pos),1))
    for stim in list_of_stim_same_pos:
        info_unit_spike_current = spikes[spikes['stimulus_presentation_id']==stim]
        spikes_table_current = spikes_bins_table(info_unit_spike_current,time_bins,unit_IDs)
        data.append(spikes_table_current.values.tolist())
    Data = np.array(data)
    return Data , Train_outputs , Test_outputs

def spikes_bins_table(info_unit_spike,time_bins,unit_IDs):
    
    spikes_table = pd.DataFrame(0,columns=time_bins[:-1], index=unit_IDs)
    for t in range(len(time_bins)-1):
        
        Unit_IDs_in_bin , Unit_IDs_counts = get_unitID_in_bin(time_bins[t],time_bins[t+1],info_unit_spike)
        for u, count in Unit_IDs_counts.items(): 
            spikes_table.loc[u, time_bins[t]] = count
        
    return spikes_table

def get_unitID_in_bin(start_time,end_time,info_unit_spike):
    condition = ((info_unit_spike['time_since_stimulus_presentation_onset'] < end_time) &( start_time< info_unit_spike['time_since_stimulus_presentation_onset']))
    Unit_IDs = info_unit_spike.loc[condition,'unit_id']
    counts = Unit_IDs.value_counts()
    repeated_unit_ids = np.repeat(counts.index, counts.values)
    # Unit_IDs dataframe contains unit_IDs of neurons which had spikes in this interval. 
    return Unit_IDs.values , counts.to_dict()

def adaptive_training_with_matrix_split(train_data,test_data,train_output,test_output ,adaptive_training_matrix):
    
    Classes = np.matmul(adaptive_training_matrix,train_data)
    euclidean_dis_train , _,_ = Test_model_efficient_gabor_new_split(Classes,train_data,train_output)
    euclidean_dis_test , y_true_test,y_pred_test = Test_model_efficient_gabor_new_split(Classes,test_data,test_output)
    accuracy_grid_test = plot_heatmap_of_accuracy(y_true_test,y_pred_test)
    return euclidean_dis_train , euclidean_dis_test , accuracy_grid_test
def Test_model_efficient_gabor_new_split(Classes,input_data,output):

    y_true_tuple = output
    y_true_flat = np.stack([encode_pos[row] for row in output])
    #rearrenged_data = np.transpose(np.stack([row[1] for row in data]))
    input_data = np.transpose(input_data)
    class_samples = np.matmul(Classes,input_data)
    class_norm = LA.norm(Classes,axis = 1).reshape(len(Classes),1)
    data_norm = LA.norm(input_data,axis = 0).reshape(1,input_data.shape[1])
    class_data_norm = np.matmul(class_norm,data_norm)
    similarity_all_data = class_samples/class_data_norm
    y_pred = np.argmax(similarity_all_data, axis=0)
    y_pred_tuple = [decode_pos[i] for i in y_pred]
    euclidean_dis = np.linalg.norm(np.array(y_pred_tuple) - np.array(y_true_tuple), axis=1)

    return euclidean_dis , y_true_flat, y_pred

def adaptive_training_with_matrix_split_confusion_matrix(train_data,test_data,train_output,test_output ,adaptive_training_matrix):
    
    Classes = np.matmul(adaptive_training_matrix,train_data)
    euclidean_dis_train , _,_ = Test_model_efficient_gabor_new_split(Classes,train_data,train_output)
    euclidean_dis_test , y_true_test,y_pred_test = Test_model_efficient_gabor_new_split(Classes,test_data,test_output)
    cm = confusion_matrix(y_true_test,y_pred_test)
    return euclidean_dis_train , euclidean_dis_test , cm
def compute_wasserstein_distance(cm1,cm2):
    # Flatten both matrices
    flat1 = cm1.flatten()
    flat2 = cm2.flatten()

    # Normalize
    flat1_norm = flat1 / flat1.sum()
    flat2_norm = flat2 / flat2.sum()

    # Create positions for each element in the flattened matrix
    positions = np.arange(len(flat1))

    # Compute EMD
    emd_global = wasserstein_distance(positions, positions, u_weights=flat1_norm, v_weights=flat2_norm)
    return emd_global

def summing_spikes_over_random_size_time_bins(data,time_bins):
    new_data = np.array([np.sum(data[:,: , time_bins[i]:time_bins[i+1]], axis=2) for i in range(len(time_bins)-1)])
    new_data_T= np.transpose(new_data, (1, 2, 0))
    return new_data_T

def shuffle_spike_times(input_data):
    perms = np.array([np.random.permutation(input_data.shape[2]) for _ in range(input_data.shape[0])])
    perms = perms[:, np.newaxis, :]  # Shape: (3, 1, 8)

    # Use take_along_axis to apply the shuffle efficiently
    shuffled_data = np.take_along_axis(input_data, perms, axis=2)
    return shuffled_data

def summing_spikes_over_random_size_time_bins(data,time_bins):
    new_data = np.array([np.sum(data[:,: , time_bins[i]:time_bins[i+1]], axis=2) for i in range(len(time_bins)-1)])
    new_data_T= np.transpose(new_data, (1, 2, 0))
    return new_data_T

def get_the_dict_result_sweeping_new_all_center_points_Right(path,which,iterations):
    time_bins = list(range(0, 251, 1))
    step_size = 4
    exploring_points = np.concatenate(([0],np.arange(1,len(time_bins)-1)))
    results_right = {}
    results_left = {}
    center_points =  list(range(0,len(time_bins)-1 , 1))
    for center in center_points:  
        results_right[center] = {}
        results_left[center] = {}

    for center in center_points:  
#         if center != 71:
#         print('center',center)
        path_e = os.path.join(path,f'test_error{center:03}.npy')

        all_data_center = []
        for iteration in range(1,iterations):
#             print('iteration',iteration)
            path_i = path_e.replace('/0001/','/'+f'{iteration:04}'+'/')
            if os.path.exists(path_i):

                data = np.load(path_i)
                all_data_center.append(data)
        mean_data_over_trials = np.mean(all_data_center,axis = 0)
#             print(f'Center: {center} data : {np.array(all_data_center).shape}')
        for i , ep in enumerate(exploring_points):  
            if center+ep <= (len(time_bins)-2):
                results_right[center][center+ep] = mean_data_over_trials[i]
                results_left[center+ep][center] = mean_data_over_trials[i]


    return results_right , results_left


def get_the_dict_result_sweeping_new_all_center_points_Right(path,which,iterations):
    time_bins = list(range(0, 251, 1))
    step_size = 4
    exploring_points = np.concatenate(([0],np.arange(1,len(time_bins)-1)))
    results_right = {}
    results_left = {}
    center_points =  list(range(0,len(time_bins)-1 , 1))
    for center in center_points:  
        results_right[center] = {}
        results_left[center] = {}

    for center in center_points:  
#         if center != 71:
#         print('center',center)
        path_e = os.path.join(path,f'test_error{center:03}.npy')

        all_data_center = []
        for iteration in range(1,iterations):
#             print('iteration',iteration)
            path_i = path_e.replace('/00/','/'+f'{iteration:02}'+'/')
#             print('path',path_i)
            if os.path.exists(path_i):
#                 print('path_i',path_i)
                data = np.load(path_i)
                all_data_center.append(data)
        mean_data_over_trials = np.mean(all_data_center,axis = 0)
#             print(f'Center: {center} data : {np.array(all_data_center).shape}')
        for i , ep in enumerate(exploring_points):  
            if center+ep <= (len(time_bins)-2):
                results_right[center][center+ep] = mean_data_over_trials[i]
                results_left[center+ep][center] = mean_data_over_trials[i]


    return results_right , results_left

    
def plot_scatter_macroscopic_troughs_band_pass_w_o_plot(results_right,results_left,pr,freq_band):

    # Sampling frequency (fs) in Hz, given sampling interval is 2 ms
    fs = 1000  # 500 Hz corresponds to 2 ms sampling interval
    #cutoff = 40  # Low-pass filter cutoff frequency at 30 Hz
    troughs_all = []  # List to store trough times for each plot

    colormap = cm.viridis
    n_colors = len(results_left)
    colors = colormap(np.linspace(0, 1, n_colors))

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
        b, a = signal.butter(4, high, btype='low')
        y_filtered = signal.filtfilt(b, a, y_left_right)

        # Extract troughs (local minima)
        trough_indices, _ = find_peaks(y_filtered,distance = fs//highcut,prominence=pr)
        trough_times = x_left_right[trough_indices]  # Get the time points of the troughs
        troughs_all.append(trough_times)  # Store for raster plot
        
    return troughs_all

###########################################################################################
def encode_decode_frame(List_of_Frames):
    encode_frame = {}
    decode_frame = {}
    counter = 0 
    for frame in List_of_Frames:
        encode_frame[frame] = counter
        decode_frame[counter] = frame
        counter +=1
    return encode_frame , decode_frame
    
def Adaptive_training_natural_scenes_efficient_matrix(Train_data,Test_data,epochs):
    Train_sample_each_frame = 40
    Test_sample_each_frame = 10
    
#     random.shuffle(Train_data)
#     random.shuffle(Test_data)
    
    Classes = np.zeros((len(List_of_Frames),D))
    adaptive_training_matrix = np.zeros((num_classes,len(Train_data)))
    # training model
    for epoch in tqdm(range(epochs), ascii=True,desc='training on epochs'):

        for i in range(len(Train_data)):

            frame = Train_data[i][0]
            data = Train_data[i][1]
            flat_frame = encode_frame[frame]
            
            deltas,predicted_flat_frame = check_similarity_to_all_classes_and_get_max_efficient(Classes,data,epoch,i)
            Classes , adaptive_training_matrix = update_classes_natural_scenes_matrix(Classes,adaptive_training_matrix,deltas,data,flat_frame,predicted_flat_frame,i)

        print("________________epoch________________ :  ",epoch)
        print("train")
        y_true_train , y_pred_train = Test_model(Classes,Train_data)    
        averaging_metrics(y_true_train ,y_pred_train,'micro')
        averaging_metrics(y_true_train ,y_pred_train,'macro')


        print("test")
        y_true_test , y_pred_test = Test_model(Classes,Test_data)
        averaging_metrics(y_true_test ,y_pred_test,'micro')
        averaging_metrics(y_true_test ,y_pred_test,'macro')
        
    precision, recall, f1_train, _ = precision_recall_fscore_support(y_true_train ,y_pred_train)
    precision, recall, f1_test, _ = precision_recall_fscore_support(y_true_test ,y_pred_test)


#     plot_heatmap(y_true_train , y_pred_train )
#     plot_heatmap(y_true_test , y_pred_test )
    return f1_train , f1_test , adaptive_training_matrix
    
def averaging_metrics(y_true, y_pred,average):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=average)
    if average == 'micro':
        print(f"Micro-averaged precision: {precision}")
        print(f"Micro-averaged recall: {recall}")
        print(f"Micro-averaged F1-score: {f1}")
    elif average == 'macro':
        print(f"Macro-averaged precision: {precision}")
        print(f"Macro-averaged recall: {recall}")
        print(f"Macro-averaged F1-score: {f1}")
    return precision, recall, f1



def check_similarity_to_all_classes_and_get_max_efficient(Classes,data,epoch, i):#salam

    results = np.matmul(Classes,data.reshape((D,1)))
    class_data_norm = LA.norm(Classes, axis=1) * LA.norm(data)     
    class_data_norm = class_data_norm.reshape((len(Classes), 1))
    delta = np.where(class_data_norm == 0, 0, results / class_data_norm)
    max_value = np.max(delta)
    # print('max_value' ,max_value) 
    indices = np.where(delta == max_value)[0]
    # print('indices',indices)
    # random_argmax = random.choice(indices)
    random_argmax = tie_pick_from_indices(indices, epoch, i, BASE_SEED)
    # print('random_argmax',random_argmax)
    return delta,random_argmax

def update_classes_natural_scenes(Classes,deltas,encoded_data_stim,frame,predicted_frame):
    if frame == predicted_frame:

        temp = eta_center*(1 - deltas[frame])*encoded_data_stim
        Classes[frame] += temp.reshape(D)
                
    else:
        temp1= eta_center*(deltas[predicted_frame] - deltas[frame])*encoded_data_stim
        Classes[predicted_frame] -= temp1.reshape(D)
        temp2 = eta_center*(deltas[predicted_frame] - deltas[frame])*encoded_data_stim
        Classes[frame] += temp2.reshape(D)
    return Classes


def Test_model(Classes,data):
    y_true = np.stack([encode_frame[row[0]] for row in data])
    rearrenged_data = np.transpose(np.stack([row[1] for row in data]))
    class_samples = np.matmul(Classes,rearrenged_data)
    class_norm = LA.norm(Classes,axis = 1).reshape(len(Classes),1)
    data_norm = LA.norm(rearrenged_data,axis = 0).reshape(1,rearrenged_data.shape[1])
    class_data_norm = np.matmul(class_norm,data_norm)
    similarity_all_data = class_samples/class_data_norm
    y_pred = np.argmax(similarity_all_data, axis=0)
    
    return y_true,y_pred


def adaptive_training_with_matrix_split_NS(train_data,test_data,train_output,test_output ,adaptive_training_matrix):
    
    Classes = np.matmul(adaptive_training_matrix,train_data)
    f1_train , t_train = Test_model_efficient_new_split_NS(Classes,train_data,train_output)
    f1_test , t_test = Test_model_efficient_new_split_NS(Classes,test_data,test_output)
    return f1_train , f1_test

def Test_model_efficient_new_split_NS(Classes,input_data,output):
    tic = 1
    
    y_true_flat = np.stack([encode_frame[row] for row in output])
    
    #rearrenged_data = np.transpose(np.stack([row[1] for row in data]))
    input_data = np.transpose(input_data)
    class_samples = np.matmul(Classes,input_data)
    class_norm = LA.norm(Classes,axis = 1).reshape(len(Classes),1)
    data_norm = LA.norm(input_data,axis = 0).reshape(1,input_data.shape[1])
    class_data_norm = np.matmul(class_norm,data_norm)
    similarity_all_data = class_samples/class_data_norm
    y_pred_flat = np.argmax(similarity_all_data, axis=0)
    
    f1 = f1_score(y_true_flat, y_pred_flat, average='macro')
    tac = 2
    return f1 , tac-tic


def adaptive_training_with_matrix_split(train_data,test_data,train_output,test_output ,adaptive_training_matrix):
    
    Classes = np.matmul(adaptive_training_matrix,train_data)
    euclidean_dis_train , t_train = Test_model_efficient_gabor_new_split(Classes,train_data,train_output)
    euclidean_dis_test , t_test = Test_model_efficient_gabor_new_split(Classes,test_data,test_output)
    return euclidean_dis_train , euclidean_dis_test


def update_classes_natural_scenes_matrix(Classes,adaptive_training_matrix,deltas,encoded_data_stim,frame,predicted_frame,data_id):
    if frame == predicted_frame:

        temp = eta_center*(1 - deltas[frame])*encoded_data_stim
        Classes[frame] += temp.reshape(D)
        adaptive_training_matrix[frame,data_id] += eta_center*(1 - deltas[frame])
                
    else:
        temp1= eta_center*(deltas[predicted_frame] - deltas[frame])*encoded_data_stim
        Classes[predicted_frame] -= temp1.reshape(D)
        adaptive_training_matrix[predicted_frame,data_id] = eta_center*(deltas[predicted_frame] - deltas[frame])
        
        temp2 = eta_center*(deltas[predicted_frame] - deltas[frame])*encoded_data_stim
        Classes[frame] += temp2.reshape(D)
        adaptive_training_matrix[frame,data_id] += eta_center*(deltas[predicted_frame] - deltas[frame])
    return Classes, adaptive_training_matrix
    
def tie_pick_from_indices(indices, epoch, i, base_seed):
    """Deterministic tie-breaker without RNG.
       indices: 1D NumPy or CuPy array (or list). Returns Python int."""
    L = int(indices.shape[0] if hasattr(indices, "shape") else len(indices))
    if L <= 1:
        return int(indices[0]) if L else 0

    mask = (1 << 64) - 1
    key = (int(base_seed)
           ^ (int(epoch) * 0xBF58476D1CE4E5B9)
           ^ (int(i)     * 0x94D049BB133111EB)) & mask
    key = ((key ^ (key >> 30)) * 0xbf58476d1ce4e5b9) & mask
    key = ((key ^ (key >> 27)) * 0x94d049bb133111eb) & mask
    key = (key ^ (key >> 31)) & mask
    j = int(key % L)

    try:
        return int(indices[j])
    except Exception:
        return int(indices[j].item())

##################################################################################
def step_4_decoding_random_brackets_after_first_boundry(iteration_ID):

    path_1 = os.path.join(path_r, 'decoding_based_on_random_brackets_after_first_boundry')
    os.makedirs(path_1, exist_ok=True)
    

    
    path_to_save = os.path.join(path_1, f'class_{ci}')
    os.makedirs(path_to_save, exist_ok=True)


    path_i = os.path.join(path_to_save, f'{iteration_ID:02}')
    os.makedirs(path_i, exist_ok=True)

    seed = 20 *iteration_ID + 40
    np.random.seed(seed)
    random.seed(seed)
    
    # split test and train
    original_Train_data_001 , original_Test_data_001 = split_train_test(data,seed)
    original_Train_data  = np.ascontiguousarray(original_Train_data_001 , dtype=np.float32)
    original_Test_data  = np.ascontiguousarray(original_Test_data_001 , dtype=np.float32)

    
    number = random.randint(1, 10)
    interior = sorted(random.sample(range(peaks_real[0], 250), number))
    time_bins = [0]+ [peaks_real[0]] + interior + [250]
    
    summed_train_data =  summing_spikes_over_random_size_time_bins(original_Train_data,time_bins)
    summed_test_data =  summing_spikes_over_random_size_time_bins(original_Test_data,time_bins)

    original_Train_spatially_encoded_data = encode_spatially_all_stims_together(np.array(summed_train_data),encoded_all_units)
    original_Test_spatially_encoded_data = encode_spatially_all_stims_together(np.array(summed_test_data),encoded_all_units)
    
    

    encoded_time_hypervector = generate_random_time_hypervector_random_size_time_bins(time_bins)
    Train_spatial_temporal_encoded_data, Train_data = encode_temporally_all_new(original_Train_spatially_encoded_data,encoded_time_hypervector,Train_outputs)
    Test_spatial_temporal_encoded_data, Test_data = encode_temporally_all_new(original_Test_spatially_encoded_data,encoded_time_hypervector,Test_outputs)
    
    
    
    euclidean_dis_train ,euclidean_dis_test ,adaptive_training_matrix = Adaptive_training_natural_scenes_efficient_matrix(Train_data , Test_data,5) 
    np.save(os.path.join(path_i,'euclidean_error.npy'),euclidean_dis_test)


def step_3_decoding_random_brackets(iteration_ID):
    
    path_1 = os.path.join(path_r, 'decoding_based_on_random_brackets')
    os.makedirs(path_1, exist_ok=True)
    

    path_to_save = os.path.join(path_1, f'class_{ci}')
    os.makedirs(path_to_save, exist_ok=True)


    path_i = os.path.join(path_to_save, f'{iteration_ID:02}')
    os.makedirs(path_i, exist_ok=True)

    seed = 20 *iteration_ID + 40
    np.random.seed(seed)
    random.seed(seed)
    
    # split test and train
    original_Train_data_001 , original_Test_data_001 = split_train_test(data,seed)
    original_Train_data  = np.ascontiguousarray(original_Train_data_001 , dtype=np.float32)
    original_Test_data  = np.ascontiguousarray(original_Test_data_001 , dtype=np.float32)

    
    number = random.randint(1, 10)
    interior = sorted(random.sample(range(1, 250), number))
    time_bins = [0] + interior + [250]
    
    summed_train_data =  summing_spikes_over_random_size_time_bins(original_Train_data,time_bins)
    summed_test_data =  summing_spikes_over_random_size_time_bins(original_Test_data,time_bins)

    original_Train_spatially_encoded_data = encode_spatially_all_stims_together(np.array(summed_train_data),encoded_all_units)
    original_Test_spatially_encoded_data = encode_spatially_all_stims_together(np.array(summed_test_data),encoded_all_units)
    
    

    encoded_time_hypervector = generate_random_time_hypervector_random_size_time_bins(time_bins)
    Train_spatial_temporal_encoded_data, Train_data = encode_temporally_all_new(original_Train_spatially_encoded_data,encoded_time_hypervector,Train_outputs)
    Test_spatial_temporal_encoded_data, Test_data = encode_temporally_all_new(original_Test_spatially_encoded_data,encoded_time_hypervector,Test_outputs)
    
    
    
    euclidean_dis_train ,euclidean_dis_test ,adaptive_training_matrix = Adaptive_training_natural_scenes_efficient_matrix(Train_data , Test_data,5) 


    np.save(os.path.join(path_i,'euclidean_error.npy'),euclidean_dis_test)


    
def step_2_decoding_first_bracket(iteration_ID):
    
    path_1 = os.path.join(path_r, 'decoding_based_on_brackets_just_first_bracket_real_data')
    os.makedirs(path_1, exist_ok=True)
    

    
    path_to_save = os.path.join(path_1, f'class_{ci}')
    os.makedirs(path_to_save, exist_ok=True)


    path_i = os.path.join(path_to_save, f'{iteration_ID:02}')
    os.makedirs(path_i, exist_ok=True)

    seed = 20 *iteration_ID + 40
    np.random.seed(seed)
    random.seed(seed)
    
    
    # split test and train
    original_Train_data_001 , original_Test_data_001 = split_train_test(data,seed)
    original_Train_data  = np.ascontiguousarray(original_Train_data_001 , dtype=np.float32)
    original_Test_data  = np.ascontiguousarray(original_Test_data_001 , dtype=np.float32)


    
    #time_bins = list([0,65,250])
    time_bins = [0]+ [peaks_real[0]] + [250]
    summed_train_data =  summing_spikes_over_random_size_time_bins(original_Train_data,time_bins)
    summed_test_data =  summing_spikes_over_random_size_time_bins(original_Test_data,time_bins)

    original_Train_spatially_encoded_data = encode_spatially_all_stims_together(np.array(summed_train_data),encoded_all_units)
    original_Test_spatially_encoded_data = encode_spatially_all_stims_together(np.array(summed_test_data),encoded_all_units)
    
    

    encoded_time_hypervector = generate_random_time_hypervector_random_size_time_bins(time_bins)
    Train_spatial_temporal_encoded_data, Train_data = encode_temporally_all_new(original_Train_spatially_encoded_data,encoded_time_hypervector,Train_outputs)
    Test_spatial_temporal_encoded_data, Test_data = encode_temporally_all_new(original_Test_spatially_encoded_data,encoded_time_hypervector,Test_outputs)
    
    
    
    euclidean_dis_train ,euclidean_dis_test ,adaptive_training_matrix = Adaptive_training_natural_scenes_efficient_matrix(Train_data , Test_data,5) 


    np.save(os.path.join(path_i,'euclidean_error.npy'),euclidean_dis_test)


    
def step_1_decoding_brackets(iteration_ID):
    
    path_1 = os.path.join(path_r, 'decoding_based_on_brackets_from_real_data')
    os.makedirs(path_1, exist_ok=True)
    
    
    path_to_save = os.path.join(path_1, f'class_{ci}')
    os.makedirs(path_to_save, exist_ok=True)


    path_i = os.path.join(path_to_save, f'{iteration_ID:02}')
    os.makedirs(path_i, exist_ok=True)

    seed = 10 * iteration_ID + 20
    np.random.seed(seed)
    random.seed(seed)
    
    # split test and train
    original_Train_data_001 , original_Test_data_001 = split_train_test(data,seed)
    original_Train_data  = np.ascontiguousarray(original_Train_data_001 , dtype=np.float32)
    original_Test_data  = np.ascontiguousarray(original_Test_data_001 , dtype=np.float32)


    
    #time_bins = list([0,65,155,190,230,250])
    time_bins = [0]+list(peaks_real) + [250]
    summed_train_data =  summing_spikes_over_random_size_time_bins(original_Train_data,time_bins)
    summed_test_data =  summing_spikes_over_random_size_time_bins(original_Test_data,time_bins)

    original_Train_spatially_encoded_data = encode_spatially_all_stims_together(np.array(summed_train_data),encoded_all_units)
    original_Test_spatially_encoded_data = encode_spatially_all_stims_together(np.array(summed_test_data),encoded_all_units)
    
    

    encoded_time_hypervector = generate_random_time_hypervector_random_size_time_bins(time_bins)
    Train_spatial_temporal_encoded_data, Train_data = encode_temporally_all_new(original_Train_spatially_encoded_data,encoded_time_hypervector,Train_outputs)
    Test_spatial_temporal_encoded_data, Test_data = encode_temporally_all_new(original_Test_spatially_encoded_data,encoded_time_hypervector,Test_outputs)
    
    
    
    euclidean_dis_train ,euclidean_dis_test ,adaptive_training_matrix= Adaptive_training_natural_scenes_efficient_matrix(Train_data , Test_data,5) 


    np.save(os.path.join(path_i,'euclidean_error.npy'),euclidean_dis_test)


def encode_orientation(List_of_orientation):
    encode_ori = {}
    for i,ori in enumerate(List_of_orientation):
        encode_ori[ori] = i
    return encode_ori

def split_train_test(data,random_seed):
    train_data = []
    test_data = []
    for i in range(data.shape[0]):
        class_data = data[i]
        class_train, class_test = train_test_split(class_data, test_size=5, random_state=random_seed)

        # Append to train and test lists
        train_data.extend(class_train)
        test_data.extend(class_test)
        
    train_data = np.array(train_data)
    test_data = np.array(test_data)
    
    return np.array(train_data), np.array(test_data)

################################################################################################################
#Parameters
D = 1000
sample_size = 10
eta_center = 0.01
eta_region = 0.001

L_spike = np.random.choice([-1, 1], size=D)
L_not_spike = (-1)*L_spike

dict_class = {
'class_0' : [0,45,90,135],
'class_1' : [180,225,270,315]
}
###############################################################################################################################################
############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = sys.argv[1]
interval_st = int(sys.argv[2])
br = sys.argv[3]
directory_name = sys.argv[4]
fr=sys.argv[5]
iteration_ID = int(sys.argv[6])
print('directory_name',directory_name)


############################################################################################
parts = directory_name.split('_')
ci = int(parts[3])
class_number = ci
List_of_orientations = dict_class[f'class_{class_number}']
List_of_Frames = List_of_orientations
encode_frame = encode_orientation(List_of_orientations)

discardeed_information = 0
############################################################################################

random_seed = 100 + iteration_ID
np.random.seed(random_seed)

# Define the base path and create directories
Path = '../../bigdata/Optimization_problem/'  # Define your base path
# Path = '../Optimization_problem/'

Path = os.path.join(Path,'drifting_gratings')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

# path_br = os.path.join(Path, br_)
path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)

path_br = os.path.join(path_br, f'interval_{interval_st}_{interval_st+250}')
os.makedirs(path_br, exist_ok=True)

path_freq = os.path.join(path_br, f'frequency_{fr}')
os.makedirs(path_br, exist_ok=True)



path_Initial_Data = os.path.join(path_freq, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)


data_path = os.path.join(path_Initial_Data, "Data.npz")


loaded = np.load(data_path)

data = loaded['data']
Train_outputs = loaded['Train_outputs']
Test_outputs = loaded['Test_outputs'] 
# Train_outputs = [tuple(i) for i in Train_outputs]
# Test_outputs = [tuple(i) for i in Test_outputs]
print('data',data.shape)
num_classes, _ ,num_neurons, _  = data.shape

odir = directory_name.replace("Initial_Data_", "")


###############################################################################

#encoded_all_units = encode_all_units_seperating_region_random_not_RF_new(num_neurons)
#encoded_time_hypervector = generate_random_time_hypervector_random_size_time_bins(time_bins)
###############################################################################



base_real = os.path.join(path_freq,f'sweeping_merging_modified/{odir}')

dir_right = os.path.join(base_real, "right")
path_Rl   = os.path.join(dir_right, "Rl.pkl")
path_Rr   = os.path.join(dir_right, "Rr.pkl")

if os.path.isfile(path_Rl) and os.path.isfile(path_Rr):

    with open(path_Rl, "rb") as f:
        Rl = pickle.load(f)
    with open(path_Rr, "rb") as f:
        Rr = pickle.load(f)
else:
    # 2) load right & left, then get all_troughs
    Rr, Rl = get_the_dict_result_sweeping_new_all_center_points_Right(
        os.path.join(dir_right, "00/"), "right", 101
    )

    os.makedirs(dir_right, exist_ok=True)
    with open(path_Rl, "wb") as f:
        pickle.dump(Rl, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(path_Rr, "wb") as f:
        pickle.dump(Rr, f, protocol=pickle.HIGHEST_PROTOCOL)

all_troughs = plot_scatter_macroscopic_troughs_band_pass_w_o_plot(
                Rr, Rl, 0, [1,30])

flat_times = np.concatenate(all_troughs)
kde = gaussian_kde(flat_times, bw_method=0.05)
time = np.arange(0, 250) 
kde_vals_real = kde(time) 

peaks_real, _ = find_peaks(kde_vals_real, prominence=0.005) 
############################

# Define the base path and create directories
Path = '../../bigdata/Optimization_problem/'  # Define your base path

Path = os.path.join(Path,'NEW_validating_the_decoding_accuracy_of_brackets_DG')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)

path_br = os.path.join(path_br, f'interval_{interval_st}_{interval_st+250}')
os.makedirs(path_br, exist_ok=True)

path_freq = os.path.join(path_br, f'frequency_{fr}')
os.makedirs(path_freq, exist_ok=True)

path_r = os.path.join(path_freq,  'real')
os.makedirs(path_r, exist_ok=True)



bin_ = 0.001
time_bins = np.linspace(0,0.250- round(0.250-bin_*int(np.floor(0.250/bin_)),3), int(np.floor(0.250/bin_))+1)

###############################################################################

encoded_all_units = encode_all_units_seperating_region_random_not_RF_new(num_neurons)
#encoded_time_hypervector = generate_random_time_hypervector_random_size_time_bins(time_bins)
###############################################################################

print('step_1_decoding_brackets is running ...')
step_1_decoding_brackets(iteration_ID)
print('step_2_decoding_first_brackets is running ...')
step_2_decoding_first_bracket(iteration_ID)
print('step_3_decoding_random_brackets is running ...')
step_3_decoding_random_brackets(iteration_ID)
print('step_4_decoding_random_brackets_after_first_boundry is running ...')
step_4_decoding_random_brackets_after_first_boundry(iteration_ID)
