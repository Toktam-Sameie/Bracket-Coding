import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
from sklearn.model_selection import train_test_split
import sys
from sklearn.metrics import f1_score
from joblib import Parallel, delayed
from scipy.spatial.distance import cosine, euclidean
# np.random.seed(42)

print('-----------Hi there--------------')


eligible_brain_regions = ['VISp','VISam', 'VISal', 'VISrl', 'VISmma','VISpm', 'VISl','VISli','CA1', 'CA2', 'CA3','SUB', 'ProS','DG','TH', 'LP', 'LGv', 'LGd', 'PP', 'PIL', 'MGv', 'PO', 'Eth', 'POL','APN','ZI'
,'VPL', 'IGL',' SGN', 'VPN', 'LD', 'POT','MRN', 'MB', 'NOT','PPT','OP','SCig']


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

from scipy.stats import wilcoxon
def Wilcoxon_signed_rank(X,Y,alternative):
    res = wilcoxon(X,Y,alternative=alternative)
#     print('pvalue',res.pvalue)
    return res.pvalue

def encode_decode_position(List_of_positions):
    encode_pos = {}
    decode_pos = {}
    counter = 0 
    for pos in List_of_positions:
        encode_pos[pos] = counter
        decode_pos[counter] = pos
        counter +=1
    return encode_pos , decode_pos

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

def split_train_test(data,random_seed):
    train_data = []
    test_data = []
    for i in range(data.shape[0]):
        class_data = data[i]
        class_train, class_test = train_test_split(class_data, test_size=10, random_state=random_seed)

        # Append to train and test lists
        train_data.extend(class_train)
        test_data.extend(class_test)
        
    train_data = np.array(train_data)
    test_data = np.array(test_data)
    
    train_data = train_data[:,:,discardeed_information:250]
    test_data = test_data[:,:,discardeed_information:250]

    return np.array(train_data), np.array(test_data)

def encode_spatially_all_stims_together(data_stims, encoded_all_units):
    
    neuron_spiked = encoded_all_units*L_spike.reshape(1,D)
    sum_encoded_units = np.matmul(np.transpose(data_stims,(0,2,1)), neuron_spiked)
    return sum_encoded_units

def generating_random_size_time_bins(mu,sigma,lower_bound, upper_bound):
    time_bins = []
    time_bins.append(0)
    duration = 250 + lower_bound + upper_bound # lower_bound & upper_bound not in ms
    while True:
        
        random_number = np.random.normal(mu, sigma)
        new_start_bin = time_bins[-1]+ round(random_number)
        if new_start_bin >= duration:
            time_bins.append(duration)
            break
        else :
            time_bins.append(new_start_bin)
            
    return time_bins 

def summing_spikes_over_random_size_time_bins(data,time_bins):
    new_data = np.array([np.sum(data[:,: , time_bins[i]:time_bins[i+1]], axis=2) for i in range(len(time_bins)-1)])
    new_data_T= np.transpose(new_data, (1, 2, 0))
    return new_data_T

def generate_random_time_hypervector_random_size_time_bins(time_bins):
    num_of_HV = len(time_bins)-1
    ID_random_HV = np.arange(num_of_HV)
    time_hypervectors = np.zeros((num_of_HV,D))
    time_hypervectors = generate_random_vecotor(time_hypervectors,ID_random_HV,D)
    return time_hypervectors

# def encode_temporally_all_new(spatial_encoded_data,encoded_time_hypervector,outputs):
#     not_boundled_encoded_data = spatial_encoded_data * encoded_time_hypervector[np.newaxis,:,:]
#     spatial_temporal_encoded_data = np.sum(not_boundled_encoded_data, axis=1)
#     encoded_data = np.array([(t,e)for t,e in zip(outputs,spatial_temporal_encoded_data)])
#     return not_boundled_encoded_data, encoded_data 
def encode_temporally_all_new(spatial_encoded_data,encoded_time_hypervector,outputs):
    spatial_temporal_encoded_data = np.sum(spatial_encoded_data * encoded_time_hypervector[np.newaxis,:,:], axis=1)
    encoded_data = np.array([(t,e)for t,e in zip(outputs,spatial_temporal_encoded_data)])
    return spatial_temporal_encoded_data, encoded_data 

def encode_temporally_efficient_subtracting_not_removing(indexes,spatial_temporal_encoded_data,spatial_encoded_array,encoded_time_hypervector,which_index):
    # indexes : must be vector but we access it like merged_bins_history[bin_interval]
    # first computing what should be subtracted
    t1 = time.time()
    #print('indexes:',indexes)
    bins_to_get_merged = spatial_encoded_array[:, indexes, :]
    product_to_be_subtracted = np.sum(bins_to_get_merged* encoded_time_hypervector[np.newaxis,indexes,:],axis = 1)
    #or 
    #product_to_be_subtracted = not_boundled_encoded_data[:,indexes, :]
    subtracted_encoded_data = spatial_temporal_encoded_data - product_to_be_subtracted
    
    
    # second computing what should be added
    merged_row = np.sum(bins_to_get_merged, axis=1)
    time_HV = encoded_time_hypervector[indexes[which_index]]
    encoded_merged_bin = merged_row * time_HV[np.newaxis,:]
    
    merged_spatial_temporal_encoded_data = subtracted_encoded_data+ encoded_merged_bin

    #encoded_data = np.array([(t,e)for t,e in zip(outputs,merged_spatial_temporal_encoded_data)])
    t2 = time.time()
    print(' time for subtracting encoding : ',t2-t1)
    return merged_spatial_temporal_encoded_data




def new_update_gabor_matrix(Classes,data,pos,flat_pos,tuple_predicted_pos,flat_predicted_pos,delta_pos, delta_predicted_pos ,eta_center,adaptive_training_matrix,data_id):
    eta_region = eta_center /10
    if flat_pos == flat_predicted_pos:
        adaptive_training_matrix[flat_pos,data_id] += eta_center*(1 - delta_pos)
        Classes[flat_pos, :] += eta_center*(1 - delta_pos)*data
    else: # if we predict the class incorrectly

        adaptive_training_matrix[flat_pos,data_id] += eta_center*(delta_predicted_pos - delta_pos)
        Classes[flat_pos, :] += eta_center*(delta_predicted_pos - delta_pos)*data
        adaptive_training_matrix[flat_predicted_pos,data_id] -= eta_center*(delta_predicted_pos - delta_pos)
        Classes[flat_predicted_pos, :] -= eta_center*(delta_predicted_pos - delta_pos)*data       
    return Classes , adaptive_training_matrix

def Test_model_efficient_gabor_new(Classes,data):
    tic = time.time()
    y_true_tuple = np.stack([row[0] for row in data])
    y_true_flat = np.stack([encode_pos[row[0]] for row in data])
    rearrenged_data = np.transpose(np.stack([row[1] for row in data]))

    class_samples = np.matmul(Classes,rearrenged_data)
    class_norm = LA.norm(Classes,axis = 1).reshape(len(Classes),1)
    data_norm = LA.norm(rearrenged_data,axis = 0).reshape(1,rearrenged_data.shape[1])
    class_data_norm = np.matmul(class_norm,data_norm)
    similarity_all_data = class_samples/class_data_norm
    y_pred = np.argmax(similarity_all_data, axis=0)
    y_pred_tuple = [decode_pos[i] for i in y_pred]
#     print('y_pred_tuple',y_pred_tuple)
    euclidean_dis = np.linalg.norm(np.array(y_pred_tuple) - np.array(y_true_tuple), axis=1)
    tac = time.time()
#     plot_heatmap_of_accuracy(y_true_flat,y_pred)
    return euclidean_dis , tac-tic

def plot_heatmap_of_accuracy(y_true_test,y_pred_test):
    num_classes = 9  # Adjust this based on the number of classes
    accuracy_per_class = np.zeros(num_classes)

    # Loop over each class
    for class_id in range(num_classes):
        # Get indices where y_true equals class_id
        class_indices = (y_true_test == class_id)

        # Get the number of correct predictions for this class
        correct_predictions = np.sum((y_true_test[class_indices] == y_pred_test[class_indices]))

        # Total samples in the class
        total_samples = np.sum(class_indices)

        # Calculate accuracy for the class
        if total_samples > 0:
            accuracy_per_class[class_id] = correct_predictions / total_samples
        else:
            accuracy_per_class[class_id] = 0  # In case there are no samples in the class



    accuracy_grid = np.zeros((1, 9))

    # Fill the grid with accuracy values for each class
    for class_id in range(9):
        row, col = decode_pos[class_id]
        accuracy_grid[int(col)-layer,int(row)] = accuracy_per_class[class_id]

    # Plotting the heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(accuracy_grid, annot=True, fmt=".2f", cmap="coolwarm", cbar=False, square=True)
    plt.title("Heatmap of Class-wise Accuracy in 9x9 Grid Space")
    plt.xlabel("Grid Column")
    plt.ylabel("Grid Row")
    plt.show()

    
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

def generate_random_vecotor(time_hypervectors,ID_random_HV,D):
    for idx in ID_random_HV:
        time_hypervectors[idx] = np.random.randint(2, size=D)
    return time_hypervectors

def Adaptive_training_gabor_efficient_matrix(Train_data,Test_data,epochs):    
#     random.shuffle(Test_data)
    Classes = np.zeros((num_classes,D))
    tic = time.time()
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
            max_value = np.max(similarity_scores)
            indices = np.where(similarity_scores == max_value)[0]
            flat_predicted_pos = random.choice(indices)
            tuple_predicted_pos = decode_pos[flat_predicted_pos]
            delta_pos , delta_predicted_pos = similarity_scores[flat_pos] , max_value
#             in_region = check_in_region(pos,tuple_predicted_pos)
            #eta_center/(epoch+1)
            Classes , adaptive_training_matrix = new_update_gabor_matrix(Classes,data,pos,flat_pos,tuple_predicted_pos,flat_predicted_pos,delta_pos, delta_predicted_pos ,eta_center/(epoch+1),adaptive_training_matrix,i)
        euclidean_dis_train, _ = Test_model_efficient_gabor_new(Classes,Train_data)
        euclidean_dis_test , _ = Test_model_efficient_gabor_new(Classes,Test_data)
        euc_dis_test.append(np.mean(euclidean_dis_test))
        euc_dis_train.append(np.mean(euclidean_dis_train))

        print('** euclidean_dis_train : ',np.mean(euclidean_dis_train))
        print('++ euclidean_dis_test : ',np.mean(euclidean_dis_test))
    tac = time.time()
    return euclidean_dis_train,euclidean_dis_test , adaptive_training_matrix 

def adaptive_training_with_matrix_split(train_data,test_data,train_output,test_output ,adaptive_training_matrix):
    
    Classes = np.matmul(adaptive_training_matrix,train_data)
    euclidean_dis_train , t_train = Test_model_efficient_gabor_new_split(Classes,train_data,train_output)
    euclidean_dis_test , t_test = Test_model_efficient_gabor_new_split(Classes,test_data,test_output)
    return euclidean_dis_train , euclidean_dis_test

def Test_model_efficient_gabor_new_split(Classes,input_data,output):
    tic = time.time()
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
    tac = time.time()
    return euclidean_dis , tac-tic

def adaptive_training_with_matrix_split_f1_score(train_data,test_data,train_output,test_output ,adaptive_training_matrix):
    
    Classes = np.matmul(adaptive_training_matrix,train_data)
    f1_train , t_train = Test_model_efficient_gabor_new_split_f1_score(Classes,train_data,train_output)
    f1_test , t_test = Test_model_efficient_gabor_new_split_f1_score(Classes,test_data,test_output)
    return f1_train , f1_test

def Test_model_efficient_gabor_new_split_f1_score(Classes,input_data,output):
    tic = time.time()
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
    # euclidean_dis = np.linalg.norm(np.array(y_pred_tuple) - np.array(y_true_tuple), axis=1)
    f1 = f1_score(y_true_flat, y_pred, average='macro')
    tac = time.time()
    return f1 , tac-tic

def shuffle_spike_times_neuron_locked(input_data):
    """
    Shuffle along the last axis (axis 3) of a 4D array using a fixed seed.
    The permutation is generated independently for each combination of indices
    in axis 0 and axis 1, and then applied (broadcast) over axis 2.
    
    Parameters:
      input_data : np.array of shape (A, B, C, D)
                   Data to be shuffled along axis 3.
    
    Returns:
      shuffled_data : np.array of the same shape as input_data
    """
    # Create a local random generator with a fixed seed for reproducibility.
    rng = np.random.RandomState(100)
    
    A, B, C, D = input_data.shape
    # Prepare an array to hold a permutation for each (i, j)
    perms = np.empty((A, B, D), dtype=int)
    
    # Generate an independent permutation for each combination of axis 0 and axis 1.
    for i in range(A):
        for j in range(B):
            perms[i, j, :] = rng.permutation(D)
            
    # Reshape perms to broadcast along axis 2.
    perms = perms[:, :, np.newaxis, :]  # Shape becomes (A, B, 1, D)
    
    # Apply the permutation along axis 3.
    shuffled_data = np.take_along_axis(input_data, perms, axis=3)
    return shuffled_data

def shuffle_spike_times_neuron_independent(input_data):
    """
    Shuffle axis 3 independently for each [i, j, k] in a 4D NumPy array.

    Parameters:
    -----------
    data : np.ndarray
        A 4D NumPy array of shape (A, B, C, D)
    
    seed : int, optional
        Random seed for reproducibility.

    Returns:
    --------
    shuffled_data : np.ndarray
        A new array with axis 3 shuffled independently at each [i, j, k].
    """
    if input_data.ndim != 4:
        raise ValueError("Input must be a 4D array")

    A, B, C, D = input_data.shape
    shuffled_data = input_data.copy()

    rng = np.random.default_rng(random_seed)

    for i in range(A):
        for j in range(B):
            for k in range(C):
                rng.shuffle(shuffled_data[i, j, k])

    return shuffled_data



def shuffle_trials_across_classes(data, seed=100):
    """
    Shuffle trials across all classes (axis 0 and axis 1).
    Keeps trial structure (neurons × bins) intact.
    
    Parameters:
        data : np.array of shape (C, T, N, B)
        seed : int, for reproducibility
    
    Returns:
        shuffled_data : np.array of same shape
    """
    C, T, N, B = data.shape
    rng = np.random.default_rng(seed)
    
    # Flatten trials across classes: (C*T, N, B)
    all_trials = data.reshape(C * T, N, B)
    
    # Shuffle trials
    rng.shuffle(all_trials)  # in-place shuffle
    
    # Reshape back into (C, T, N, B)
    shuffled_data = all_trials.reshape(C, T, N, B)
    
    return shuffled_data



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

def encode_all_units_seperating_region_random_not_RF_new(num_neurons):
    encoded_all_units = []
    for unitID in range(num_neurons):
        encoded_all_units.append( np.random.choice([-1, 1], size=D))
    return np.array(encoded_all_units)

def generate_time_HVs_dimension_borrowing(n_time_bins,alpha):
    # Function to generate a random hypervector (e.g., with values in {-1, +1})
    def generate_random_hv(D):
        return np.random.choice([-1, 1], size=D)

    # Initialize hypervector series
    time_hypervectors = np.zeros((n_time_bins, D), dtype=int)
    time_hypervectors[0] = generate_random_hv(D)  # initial hypervector

    for t in range(1, n_time_bins):
        # Generate a new random vector for the current time bin
        R_t = generate_random_hv(D)

        # Combine the previous hypervector and the new random vector
        combined = alpha * time_hypervectors[t-1] + (1 - alpha) * R_t

        # Binarize the combined vector: here using sign (values >=0 become 1, else -1)
        # You could alternatively use np.where(combined >= 0, 1, -1)
        time_hypervectors[t] = np.sign(combined)
    return time_hypervectors


def Adaptive_training_gabor_efficient_matrix(Train_data,Test_data,epochs):    
#     random.shuffle(Test_data)
    Classes = np.zeros((num_classes,D))
    tic = time.time()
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
    tic = time.time()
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
    tac = time.time()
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
    tic = time.time()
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
    tac = time.time()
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




################################################################### natural scences functions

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
        tic = time.time()
        for i in range(len(Train_data)):

            frame = Train_data[i][0]
            data = Train_data[i][1]
            flat_frame = encode_frame[frame]
            
            deltas,predicted_flat_frame = check_similarity_to_all_classes_and_get_max_efficient(Classes,data)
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
    tac = time.time()

#     plot_heatmap(y_true_train , y_pred_train )
#     plot_heatmap(y_true_test , y_pred_test )
    return f1_train , f1_test , adaptive_training_matrix


def check_similarity_to_all_classes_and_get_max_efficient(Classes,data):#salam

    results = np.matmul(Classes,data.reshape((D,1)))
    class_data_norm = LA.norm(Classes, axis=1) * LA.norm(data)     
    class_data_norm = class_data_norm.reshape((len(Classes), 1))
    delta = np.where(class_data_norm == 0, 0, results / class_data_norm)
    max_value = np.max(delta)
    # print('max_value' ,max_value) 
    indices = np.where(delta == max_value)[0]
    # print('indices',indices)
    random_argmax = random.choice(indices)
    # print('random_argmax',random_argmax)
    return delta,random_argmax

    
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


def adaptive_training_with_matrix_split_NS(train_data,test_data,train_output,test_output ,adaptive_training_matrix):
    
    Classes = np.matmul(adaptive_training_matrix,train_data)
    f1_train , t_train = Test_model_efficient_new_split_NS(Classes,train_data,train_output)
    f1_test , t_test = Test_model_efficient_new_split_NS(Classes,test_data,test_output)
    return f1_train , f1_test

def Test_model_efficient_new_split_NS(Classes,input_data,output):
    tic = time.time()
    
    y_true_flat = np.stack([encode_frame[row] for row in output])
    
    #rearrenged_data = np.transpose(np.stack([row[1] for row in data]))
    input_data = np.transpose(input_data)
    class_samples = np.matmul(Classes,input_data)
    class_norm = LA.norm(Classes,axis = 1).reshape(len(Classes),1)
    data_norm = LA.norm(input_data,axis = 0).reshape(1,input_data.shape[1])
    class_data_norm = np.matmul(class_norm,data_norm)
    similarity_all_data = class_samples/class_data_norm
    y_pred_flat = np.argmax(similarity_all_data, axis=0)
    
    f1 = f1_score(y_true_flat, y_pred_flat, average=None)
    tac = time.time()
    return f1 , tac-tic

def split_train_test_from_perms(data_np, perms_all, test_size=10, L=250):
    n_classes, n_samples, n_neurons, T = data_np.shape
    train_size = n_samples - test_size
    train = np.empty((n_classes*train_size, n_neurons, L), dtype=np.float32)
    test  = np.empty((n_classes*test_size,  n_neurons, L), dtype=np.float32)
    ti = vi = 0
    for cls in range(n_classes):
        perm = perms_all[cls]                  # <-- no c_idx here
        test_idx, train_idx = perm[:test_size], perm[test_size:]
        cls_win = data_np[cls, :, :, :L].astype(np.float32, copy=False)
        train[ti:ti+train_size] = cls_win[train_idx]
        test[vi:vi+test_size]   = cls_win[test_idx]
        ti += train_size; vi += test_size
    return train, test


def one_excecusion(iteration_ID):
    print('round : ', iteration_ID)
    path_i = os.path.join(path_to_save, f'{iteration_ID:02}')
    os.makedirs(path_i, exist_ok=True)

    time_bins = list(range(0, 251-discardeed_information, 1))
    
    train, test = split_train_test_from_perms(data, perms_all, test_size=10, L=250)
    
    train = np.ascontiguousarray(train, dtype=np.float32)
    test = np.ascontiguousarray(test, dtype=np.float32)
    
    Train_spatially_encoded_data = encode_spatially_all_stims_together(train, encoded_all_units)
    Test_spatially_encoded_data = encode_spatially_all_stims_together(test, encoded_all_units)
    
    Train_spatial_temporal_encoded_data, Train_data = encode_temporally_all_new(
        Train_spatially_encoded_data, encoded_time_hypervector, Train_outputs
    )
    Test_spatial_temporal_encoded_data, Test_data = encode_temporally_all_new(
        Test_spatially_encoded_data, encoded_time_hypervector, Test_outputs
    )
    
    _, _, adaptive_training_matrix = Adaptive_training_natural_scenes_efficient_matrix(Train_data, Test_data, 5)

    sliding_window = 15
    time_bins_short = list(range(0, sliding_window+1, 1))
    encoded_time_hypervector_short = encoded_time_hypervector[0:15]
    
    errors = []
    for t in range(len(time_bins)-1-2*sliding_window):
        
        print(f'first window : ---- time bin{time_bins[t]} and {time_bins[t+sliding_window]}----')
        time_interval = [t,t+sliding_window]
        
        Train_spatial_temporal_encoded_data, Train_data_c = encode_temporally_all_new(Train_spatially_encoded_data[:,t:t+sliding_window,:],encoded_time_hypervector_short,Train_outputs)
        Test_spatial_temporal_encoded_data, Test_data_c = encode_temporally_all_new(Test_spatially_encoded_data[:,t:t+sliding_window,:],encoded_time_hypervector_short,Test_outputs)

#         Train_encoded_data = np.sum(original_Train_spatially_encoded_data[:,time_interval,:],axis =1)
#         Test_encoded_data = np.sum(original_Test_spatially_encoded_data[:,time_interval,:],axis = 1)

#         Train_data_c = np.array([(t,e)for t,e in zip(Train_outputs,Train_encoded_data)])
#         Test_data_c = np.array([(t,e)for t,e in zip(Test_outputs,Test_encoded_data)])

        Train_data = copy.deepcopy(Train_spatial_temporal_encoded_data)
        Test_data = copy.deepcopy(Test_spatial_temporal_encoded_data)

        f1_train_1 , f1_test_1 = adaptive_training_with_matrix_split_NS(Train_data , Test_data,Train_outputs,Test_outputs,adaptive_training_matrix)
        # print('accuracy_grid_test1',accuracy_grid_test1)
        
        
        print(f'second window : ---- time bin{time_bins[t+sliding_window]} and {time_bins[t+2*sliding_window]}----')
        time_interval = [t+sliding_window,t+2*sliding_window]

        Train_spatial_temporal_encoded_data, Train_data_c = encode_temporally_all_new(Train_spatially_encoded_data[:,t+sliding_window:t+2*sliding_window,:],encoded_time_hypervector_short,Train_outputs)
        Test_spatial_temporal_encoded_data, Test_data_c = encode_temporally_all_new(Test_spatially_encoded_data[:,t+sliding_window:t+2*sliding_window,:],encoded_time_hypervector_short,Test_outputs)



        Train_data = copy.deepcopy(Train_spatial_temporal_encoded_data)
        Test_data = copy.deepcopy(Test_spatial_temporal_encoded_data)

        f1_train_2 , f1_test_2 = adaptive_training_with_matrix_split_NS(Train_data , Test_data,Train_outputs,Test_outputs,adaptive_training_matrix)

        euclidean_dist_f1_scores = euclidean(f1_test_1, f1_test_2)
        print("Euclidean Distance:", euclidean_dist_f1_scores)
#         print(f'error {np.mean(euclidean_dis_test)}')
        np.save(os.path.join(path_i,f'{t:02}'+'euclidean_dist_f1_scores.npy'),euclidean_dist_f1_scores)


################################################################################################################
#Parameters
D = 1000
sample_size = 10
eta_center = 0.01
eta_region = 0.001

L_spike = np.random.choice([-1, 1], size=D)
L_not_spike = (-1)*L_spike
###############################################################################################################################################
############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]
#mode = sys.argv[2]
directory_name = sys.argv[3]
iteration_ID = int(sys.argv[4])
print('directory_name',directory_name)

#####################################################################################

parts = directory_name.split("_") 
print('parts',parts)
print('parts[0]',parts[0])
ci = int(parts[3]) 

List_of_Frames = []
for ni in range(11):
    List_of_Frames.append(10*ni +ci)
num_classes = len(List_of_Frames)
encode_frame , decode_frame = encode_decode_frame(List_of_Frames)



discardeed_information = 0
############################################################################################



random_seed = 100 + iteration_ID
np.random.seed(random_seed)

# Define the base path and create directories
Path = '../../bigdata/Optimization_problem/'  # Define your base path

Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,'natural_scenes')
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)


path_Initial_Data = os.path.join(path_br, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)


data_path = os.path.join(path_Initial_Data, "Data.npz")


loaded = np.load(data_path)

data = loaded['data']
Train_outputs = loaded['Train_outputs']
Test_outputs = loaded['Test_outputs'] 
#Train_outputs = [tuple(i) for i in Train_outputs]
#Test_outputs = [tuple(i) for i in Test_outputs]

num_neurons = data.shape[2]

path_saved_random_variables = os.path.join(path_br, 'Saved_random_variables')

path_i = os.path.join(path_saved_random_variables, f'{iteration_ID:04}')

perms_all = np.load(os.path.join(path_i, "perms_all.npy"))
encoded_all_units = np.load(os.path.join(path_i, "encoded_all_units.npy"))
encoded_time_hypervector = np.load(os.path.join(path_i, "encoded_time_hypervector.npy"))






############################

# Define the base path and create directories
Path = '../../bigdata/Optimization_problem/'  # Define your base path

Path = os.path.join(Path,'decoding_two_adjacent_windows')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,'natural_scenes')
os.makedirs(Path, exist_ok=True)


Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)


path_to_save = os.path.join(path_br, f'group_{ci}_classes')
os.makedirs(path_to_save, exist_ok=True)

bin_ = 0.001
time_bins = np.linspace(0,0.250- round(0.250-bin_*int(np.floor(0.250/bin_)),3), int(np.floor(0.250/bin_))+1)


one_excecusion(iteration_ID)


