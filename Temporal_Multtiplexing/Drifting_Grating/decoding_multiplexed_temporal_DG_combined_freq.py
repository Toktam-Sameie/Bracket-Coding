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
import os
from sklearn.model_selection import train_test_split
import sys
from sklearn.metrics import f1_score
from joblib import Parallel, delayed
import os
import numpy as np
# np.random.seed(42)

print('-----------Hi there--------------')


eligible_brain_regions = ['VISp','VISam', 'VISal', 'VISrl', 'VISmma','VISpm', 'VISl','VISli','CA1', 'CA2', 'CA3','SUB', 'ProS','DG','TH', 'LP', 'LGv', 'LGd', 'PP', 'PIL', 'MGv', 'PO', 'Eth', 'POL','APN','ZI'
,'VPL', 'IGL',' SGN', 'VPN', 'LD', 'POT','MRN', 'MB', 'NOT','PPT','OP','SCig']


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



def preparing_raw_data_whole_data(orientation):
    K_test = 5
    K_train = 10
    list_of_stim_same_orientations = list(grouped_by_sth.get_group(orientation))
    Test_outputs = [orientation]*K_test
    Train_outputs = [orientation]*K_train
    data = [] #np.zeros((len(list_of_stim_same_pos),1))
    for stim in list_of_stim_same_orientations:
        # Now I should assign 1 to units which in a specific time bin have spiked 
        info_unit_spike_current = spikes[spikes['stimulus_presentation_id']==stim]
        spikes_table_current = spikes_bins_table(info_unit_spike_current,time_bins,unit_IDs)
        data.append(spikes_table_current.values.tolist())

    Data = np.array(data)
    return Data , Train_outputs , Test_outputs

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


def encode_all_units_seperating_region_random_not_RF_new(num_neurons):
    encoded_all_units = []
    for unitID in range(num_neurons):
        encoded_all_units.append( np.random.choice([-1, 1], size=D))
    return np.array(encoded_all_units)

# def split_train_test(data):
#     train_data = []
#     test_data = []
#     for i in range(data.shape[0]):
#         class_data = data[i]
#         class_train, class_test = train_test_split(class_data, test_size=15, random_state=42)

#         # Append to train and test lists
#         train_data.extend(class_train)
#         test_data.extend(class_test)
#     return np.array(train_data), np.array(test_data)




def Test_model_efficient(Classes,data):
    tic = time.time()
    y_true = np.stack([row[0] for row in data])
#     print('y_true',y_true)
    y_true_encoded = np.stack([encode_ori[row[0]] for row in data])
#     print('y_true_encoded',y_true_encoded)
    rearrenged_data = np.transpose(np.stack([row[1] for row in data]))

    class_samples = np.matmul(Classes,rearrenged_data)
    class_norm = LA.norm(Classes,axis = 1).reshape(len(Classes),1)
    data_norm = LA.norm(rearrenged_data,axis = 0).reshape(1,rearrenged_data.shape[1])
    class_data_norm = np.matmul(class_norm,data_norm)
    similarity_all_data = class_samples/class_data_norm
    y_pred = np.argmax(similarity_all_data, axis=0)
    
    
    return y_true_encoded,y_pred

def Adaptive_training_efficient(Train_data,Test_data,epochs):    
#     random.shuffle(Test_data)
    Classes = np.zeros((len(List_of_orientation),D))
    tic = time.time()
    euc_dis_train = []
    euc_dis_test = []
    
    for epoch in tqdm(range(epochs), ascii=True,desc='training on epochs'):
        Train_data_copy = copy.deepcopy(Train_data)
        Test_data_copy = copy.deepcopy(Test_data)
        print('------ new epoch -----')
        for i in range(len(Train_data)):
            orientation = Train_data[i][0]
            data = Train_data[i][1]
            
            
            
            similarity_scores = cosine_similarity(data.reshape(1, -1), Classes)
            similarity_scores = similarity_scores.flatten()
            max_value = np.max(similarity_scores)
            indices = np.where(similarity_scores == max_value)[0]
            predicted_orientation = random.choice(indices)
            
            delta_orientation , delta_predicted_orientation = similarity_scores[encode_ori[orientation]] , max_value
            
            #eta_center/(epoch+1)
            Classes = update_classes_new(Classes,delta_orientation , delta_predicted_orientation,data,encode_ori[orientation],predicted_orientation)
#         print('##### Train')
        y_true_train,y_pred_train = Test_model_efficient(Classes,Train_data)
#         print('##### Test')
        y_true_test,y_pred_test = Test_model_efficient(Classes,Test_data)
#         print('y_true_test : ',y_true_test ,'y_pred_test : ',y_pred_test)
        precision_train, recall_train, f1_train, _ = precision_recall_fscore_support(y_true_train , y_pred_train )
        precision_test, recall_test, f1_test, _ = precision_recall_fscore_support(y_true_test , y_pred_test )
        print('----- Train -----')
        for class_label, p, r, f in zip(range(len(precision_train)), precision_train, recall_train, f1_train):
            print(f"Class {class_label}: Precision={p:.2f}, Recall={r:.2f}, F1 Score={f:.2f}")
        print('----- Test ------')
        for class_label, p, r, f in zip(range(len(precision_test)), precision_test, recall_test, f1_test):
            print(f"Class {class_label}: Precision={p:.2f}, Recall={r:.2f}, F1 Score={f:.2f}")
    print(" ")
    print("_________    test      _________")
    y_true_test,y_pred_test = Test_model_efficient(Classes,Test_data)#zizizizi
    precision, recall, f1, _ = precision_recall_fscore_support(y_true_test , y_pred_test )
    for class_label, p, r, f in zip(range(len(precision)), precision, recall, f1):
        print(f"Class {class_label}: Precision={p:.2f}, Recall={r:.2f}, F1 Score={f:.2f}")

    print("micro-averaging")
    averaging_metrics(y_true_test ,y_pred_test,'micro')
    print("macro-averaging")
    averaging_metrics(y_true_test ,y_pred_test,'macro')
        
    return f1 


def update_classes_new(Classes,deltas_frame,deltas_predicted_frame,encoded_data_stim,frame,predicted_frame):
    if frame == predicted_frame:

        temp = eta_center*(1 - deltas_frame)*encoded_data_stim
        Classes[frame] += temp.reshape(D)
        # Classes[frame] = Classes[frame].astype(float) + temp.reshape(D).astype(float)

                
    else:
        temp1= eta_center*(deltas_predicted_frame - deltas_frame)*encoded_data_stim
        Classes[predicted_frame] -= temp1.reshape(D)
        # Classes[predicted_frame] = Classes[predicted_frame].astype(float) - temp1.reshape(D).astype(float)
        
        temp2 = eta_center*encoded_data_stim
        Classes[frame] += temp2.reshape(D)
        # Classes[frame] = Classes[frame].astype(float) + temp2.reshape(D).astype(float)
    return Classes
def encode_spatially_all_stims_together(data_stims, encoded_all_units):
    
    neuron_spiked = encoded_all_units*L_spike.reshape(1,D)
    sum_encoded_units = np.matmul(np.transpose(data_stims,(0,2,1)), neuron_spiked)
    return sum_encoded_units

def summing_spikes_over_random_size_time_bins(data,time_bins):
    new_data = np.array([np.sum(data[:,: , time_bins[i]:time_bins[i+1]], axis=2) for i in range(len(time_bins)-1)])
    new_data_T= np.transpose(new_data, (1, 2, 0))
    return new_data_T

def encode_temporally_all_new(spatial_encoded_data,encoded_time_hypervector,outputs):
    not_boundled_encoded_data = spatial_encoded_data * encoded_time_hypervector[np.newaxis,:,:]
    spatial_temporal_encoded_data = np.sum(not_boundled_encoded_data, axis=1)
    #encoded_data = np.array([(t,e)for t,e in zip(outputs,spatial_temporal_encoded_data)])
    encoded_data = np.array(list(zip(outputs, spatial_temporal_encoded_data)), dtype=object)
    return spatial_temporal_encoded_data, encoded_data 

def generate_random_vecotor(time_hypervectors,ID_random_HV,D):
    for idx in ID_random_HV:
        time_hypervectors[idx] = np.random.randint(2, size=D)
    return time_hypervectors
def generate_random_time_hypervector_random_size_time_bins(time_bins):
    num_of_HV = len(time_bins)-1
    ID_random_HV = np.arange(num_of_HV)
    time_hypervectors = np.zeros((num_of_HV,D))
    time_hypervectors = generate_random_vecotor(time_hypervectors,ID_random_HV,D)
    return time_hypervectors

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
        class_train, class_test = train_test_split(class_data, test_size=15, random_state=random_seed)

        # Append to train and test lists
        train_data.extend(class_train)
        test_data.extend(class_test)
        
    train_data = np.array(train_data)
    test_data = np.array(test_data)
    
    return np.array(train_data), np.array(test_data)

def Adaptive_training_natural_scenes_efficient_matrix(Train_data,Test_data,List_of_orientations,epochs):
    Train_sample_each_frame = 10
    Test_sample_each_frame = 5
    num_classes = 4
#     random.shuffle(Train_data)
#     random.shuffle(Test_data)
    
    Classes = np.zeros((len(List_of_orientations),D))
    adaptive_training_matrix = np.zeros((num_classes,len(Train_data)))
    # training model
    for epoch in tqdm(range(epochs), ascii=True,desc='training on epochs'):
        tic = time.time()
        for i in range(len(Train_data)):

            frame = Train_data[i][0]
            data = Train_data[i][1]
            flat_frame = encode_ori[frame]
            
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


def encode_orientation(List_of_orientation):
    encode_ori = {}
    for i,ori in enumerate(List_of_orientation):
        encode_ori[ori] = i
    return encode_ori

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
    y_true = np.stack([encode_ori[row[0]] for row in data])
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
#     print(' time for subtracting encoding : ',t2-t1)
    return merged_spatial_temporal_encoded_data


def adaptive_training_with_matrix_split_NS(train_data,test_data,train_output,test_output ,adaptive_training_matrix):
    
    Classes = np.matmul(adaptive_training_matrix,train_data)
    f1_train , t_train = Test_model_efficient_new_split_NS(Classes,train_data,train_output)
    f1_test , t_test = Test_model_efficient_new_split_NS(Classes,test_data,test_output)
    return f1_train , f1_test

def Test_model_efficient_new_split_NS(Classes,input_data,output):
    tic = time.time()
    
    y_true_flat = np.stack([encode_ori[row] for row in output])
    
    #rearrenged_data = np.transpose(np.stack([row[1] for row in data]))
    input_data = np.transpose(input_data)
    class_samples = np.matmul(Classes,input_data)
    class_norm = LA.norm(Classes,axis = 1).reshape(len(Classes),1)
    data_norm = LA.norm(input_data,axis = 0).reshape(1,input_data.shape[1])
    class_data_norm = np.matmul(class_norm,data_norm)
    similarity_all_data = class_samples/class_data_norm
    y_pred_flat = np.argmax(similarity_all_data, axis=0)
    
    f1 = f1_score(y_true_flat, y_pred_flat, average='macro')
    tac = time.time()
    return f1 , tac-tic

################################################################### natural scences functions

# def encode_decode_frame(List_of_Frames):
#     encode_frame = {}
#     decode_frame = {}
#     counter = 0 
#     for frame in List_of_Frames:
#         encode_frame[frame] = counter
#         decode_frame[counter] = frame
#         counter +=1
#     return encode_frame , decode_frame
    
# def Adaptive_training_natural_scenes_efficient_matrix(Train_data,Test_data,epochs):
#     Train_sample_each_frame = 40
#     Test_sample_each_frame = 10
    
# #     random.shuffle(Train_data)
# #     random.shuffle(Test_data)
    
#     Classes = np.zeros((len(List_of_Frames),D))
#     adaptive_training_matrix = np.zeros((num_classes,len(Train_data)))
#     # training model
#     for epoch in tqdm(range(epochs), ascii=True,desc='training on epochs'):
#         tic = time.time()
#         for i in range(len(Train_data)):

#             frame = Train_data[i][0]
#             data = Train_data[i][1]
#             flat_frame = encode_frame[frame]
            
#             deltas,predicted_flat_frame = check_similarity_to_all_classes_and_get_max_efficient(Classes,data)
#             Classes , adaptive_training_matrix = update_classes_natural_scenes_matrix(Classes,adaptive_training_matrix,deltas,data,flat_frame,predicted_flat_frame,i)

#         print("________________epoch________________ :  ",epoch)
#         print("train")
#         y_true_train , y_pred_train = Test_model(Classes,Train_data)    
#         averaging_metrics(y_true_train ,y_pred_train,'micro')
#         averaging_metrics(y_true_train ,y_pred_train,'macro')


#         print("test")
#         y_true_test , y_pred_test = Test_model(Classes,Test_data)
#         averaging_metrics(y_true_test ,y_pred_test,'micro')
#         averaging_metrics(y_true_test ,y_pred_test,'macro')
        
#     precision, recall, f1_train, _ = precision_recall_fscore_support(y_true_train ,y_pred_train)
#     precision, recall, f1_test, _ = precision_recall_fscore_support(y_true_test ,y_pred_test)
#     tac = time.time()

# #     plot_heatmap(y_true_train , y_pred_train )
# #     plot_heatmap(y_true_test , y_pred_test )
#     return f1_train , f1_test , adaptive_training_matrix


# def check_similarity_to_all_classes_and_get_max_efficient(Classes,data):#salam

#     results = np.matmul(Classes,data.reshape((D,1)))
#     class_data_norm = LA.norm(Classes, axis=1) * LA.norm(data)     
#     class_data_norm = class_data_norm.reshape((len(Classes), 1))
#     delta = np.where(class_data_norm == 0, 0, results / class_data_norm)
#     max_value = np.max(delta)
#     # print('max_value' ,max_value) 
#     indices = np.where(delta == max_value)[0]
#     # print('indices',indices)
#     random_argmax = random.choice(indices)
#     # print('random_argmax',random_argmax)
#     return delta,random_argmax

    
# def update_classes_natural_scenes_matrix(Classes,adaptive_training_matrix,deltas,encoded_data_stim,frame,predicted_frame,data_id):
#     if frame == predicted_frame:

#         temp = eta_center*(1 - deltas[frame])*encoded_data_stim
#         Classes[frame] += temp.reshape(D)
#         adaptive_training_matrix[frame,data_id] += eta_center*(1 - deltas[frame])
                
#     else:
#         temp1= eta_center*(deltas[predicted_frame] - deltas[frame])*encoded_data_stim
#         Classes[predicted_frame] -= temp1.reshape(D)
#         adaptive_training_matrix[predicted_frame,data_id] = eta_center*(deltas[predicted_frame] - deltas[frame])
        
#         temp2 = eta_center*(deltas[predicted_frame] - deltas[frame])*encoded_data_stim
#         Classes[frame] += temp2.reshape(D)
#         adaptive_training_matrix[frame,data_id] += eta_center*(deltas[predicted_frame] - deltas[frame])
#     return Classes, adaptive_training_matrix

# def Test_model(Classes,data):
#     y_true = np.stack([encode_frame[row[0]] for row in data])
#     rearrenged_data = np.transpose(np.stack([row[1] for row in data]))
#     class_samples = np.matmul(Classes,rearrenged_data)
#     class_norm = LA.norm(Classes,axis = 1).reshape(len(Classes),1)
#     data_norm = LA.norm(rearrenged_data,axis = 0).reshape(1,rearrenged_data.shape[1])
#     class_data_norm = np.matmul(class_norm,data_norm)
#     similarity_all_data = class_samples/class_data_norm
#     y_pred = np.argmax(similarity_all_data, axis=0)
    
#     return y_true,y_pred

# def averaging_metrics(y_true, y_pred,average):
#     precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=average)
#     if average == 'micro':
#         print(f"Micro-averaged precision: {precision}")
#         print(f"Micro-averaged recall: {recall}")
#         print(f"Micro-averaged F1-score: {f1}")
#     elif average == 'macro':
#         print(f"Macro-averaged precision: {precision}")
#         print(f"Macro-averaged recall: {recall}")
#         print(f"Macro-averaged F1-score: {f1}")
#     return precision, recall, f1


# def adaptive_training_with_matrix_split_NS(train_data,test_data,train_output,test_output ,adaptive_training_matrix):
    
#     Classes = np.matmul(adaptive_training_matrix,train_data)
#     f1_train , t_train = Test_model_efficient_new_split_NS(Classes,train_data,train_output)
#     f1_test , t_test = Test_model_efficient_new_split_NS(Classes,test_data,test_output)
#     return f1_train , f1_test

# def Test_model_efficient_new_split_NS(Classes,input_data,output):
#     tic = time.time()
    
#     y_true_flat = np.stack([encode_frame[row] for row in output])
    
#     #rearrenged_data = np.transpose(np.stack([row[1] for row in data]))
#     input_data = np.transpose(input_data)
#     class_samples = np.matmul(Classes,input_data)
#     class_norm = LA.norm(Classes,axis = 1).reshape(len(Classes),1)
#     data_norm = LA.norm(input_data,axis = 0).reshape(1,input_data.shape[1])
#     class_data_norm = np.matmul(class_norm,data_norm)
#     similarity_all_data = class_samples/class_data_norm
#     y_pred_flat = np.argmax(similarity_all_data, axis=0)
    
#     f1 = f1_score(y_true_flat, y_pred_flat, average=None)
#     tac = time.time()
#     return f1 , tac-tic

# def split_train_test_from_perms(data_np, perms_all, test_size=10, L=250):
#     n_classes, n_samples, n_neurons, T = data_np.shape
#     train_size = n_samples - test_size
#     train = np.empty((n_classes*train_size, n_neurons, L), dtype=np.float32)
#     test  = np.empty((n_classes*test_size,  n_neurons, L), dtype=np.float32)
#     ti = vi = 0
#     for cls in range(n_classes):
#         perm = perms_all[cls]                  # <-- no c_idx here
#         test_idx, train_idx = perm[:test_size], perm[test_size:]
#         cls_win = data_np[cls, :, :, :L].astype(np.float32, copy=False)
#         train[ti:ti+train_size] = cls_win[train_idx]
#         test[vi:vi+test_size]   = cls_win[test_idx]
#         ti += train_size; vi += test_size
#     return train, test

def one_excecusion(iteration_ID):
    print('round : ', iteration_ID)
    path_i = os.path.join(path_to_save, f'{iteration_ID:02}')
    os.makedirs(path_i, exist_ok=True)
    
    time_bins = list(range(0, 251, 1))
    
    random_seed = 100 + iteration_ID 
    np.random.seed(random_seed)
    original_Train_data_001, original_Test_data_001 = split_train_test(data, random_seed)
    
    num_neurons = data.shape[2]
    encoded_all_units = encode_all_units_seperating_region_random_not_RF_new(num_neurons)
    
    original_Train_data_001 = np.ascontiguousarray(original_Train_data_001, dtype=np.float32)
    original_Test_data_001 = np.ascontiguousarray(original_Test_data_001, dtype=np.float32)
    
    Train_spatially_encoded_data = encode_spatially_all_stims_together(original_Train_data_001,encoded_all_units)
    Test_spatially_encoded_data = encode_spatially_all_stims_together(original_Test_data_001,encoded_all_units)
    time_bins = list(range(0, 251, 1))
    encoded_time_hypervector = generate_random_time_hypervector_random_size_time_bins(time_bins)
    
    Train_spatial_temporal_encoded_data, Train_data = encode_temporally_all_new(Train_spatially_encoded_data,encoded_time_hypervector,Train_outputs)
    Test_spatial_temporal_encoded_data, Test_data = encode_temporally_all_new(Test_spatially_encoded_data,encoded_time_hypervector,Test_outputs)

    _, _, adaptive_training_matrix = Adaptive_training_natural_scenes_efficient_matrix(Train_data, Test_data,List_of_orientations,2)
            

    

    sliding_window = 15
    time_bins_short = list(range(0, sliding_window+1, 1))
    encoded_time_hypervector_short = encoded_time_hypervector[0:15]


    errors = []
    
    for t in range(len(time_bins)-1-sliding_window):
        
        print(f'window : ---- time bin{time_bins[t]} and {time_bins[t+sliding_window]}----')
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


        
        np.save(os.path.join(path_i,f'{t:02}'+'_f1_score.npy'),f1_test_1)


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
BR = sys.argv[3]
directory_name = sys.argv[4]
iteration_ID = int(sys.argv[5])
print('directory_name',directory_name)


#####################################################################################

parts = directory_name.split('_')
class_number = int(parts[3])
List_of_orientations = dict_class[f'class_{class_number}']

encode_ori = encode_orientation(List_of_orientations)
############################################################################################


# Define the base path and create directories
Path = '../../bigdata/Optimization_problem/'  # Define your base path
# Path = '../Optimization_problem/'

Path = os.path.join(Path,'drifting_gratings')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

# path_br = os.path.join(Path, br_)
path_br = os.path.join(Path, BR)
os.makedirs(path_br, exist_ok=True)

path_br = os.path.join(path_br, f'interval_{interval_st}_{interval_st+250}')
os.makedirs(path_br, exist_ok=True)

path_freq = os.path.join(path_br, 'combined_frequency')
os.makedirs(path_br, exist_ok=True)


path_Initial_Data = os.path.join(path_freq, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)


data_path = os.path.join(path_Initial_Data, "Data.npz")


loaded = np.load(data_path)

data = loaded['data']
Train_outputs = loaded['Train_outputs']
Test_outputs = loaded['Test_outputs'] 



############################

bin_ = 0.001
time_bins = np.linspace(0,0.250- round(0.250-bin_*int(np.floor(0.250/bin_)),3), int(np.floor(0.250/bin_))+1)
# Define the base path and create directories
Path = '../../bigdata/Optimization_problem/'  # Define your base path

Path = os.path.join(Path,'decoding_multiplexed_temporal_code_15_ms')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,'drifting_grating')
os.makedirs(Path, exist_ok=True)


Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, BR)
os.makedirs(path_br, exist_ok=True)

path_br = os.path.join(path_br, f'interval_{interval_st}_{interval_st+250}')
os.makedirs(path_br, exist_ok=True)

path_freq = os.path.join(path_br, 'combined_frequency')
os.makedirs(path_freq, exist_ok=True)

path_r = os.path.join(path_freq,  'real')
os.makedirs(path_r, exist_ok=True)

path_to_save = os.path.join(path_r, f'class_{class_number}')
os.makedirs(path_to_save, exist_ok=True)

bin_ = 0.001
time_bins = np.linspace(0,0.250- round(0.250-bin_*int(np.floor(0.250/bin_)),3), int(np.floor(0.250/bin_))+1)



one_excecusion(iteration_ID)


