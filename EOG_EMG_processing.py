from audioop import mul
import scipy.io as scio
import numpy as np
from numpy import *
from scipy import signal
from scipy import sparse
from emd import sift
import pandas as pd
import math
import matplotlib.pyplot as plt

from detection import sw_detect
import mne 
import glob
import time


# 慢波判别
def sw_detection2(Epoch_EEG, sample_rate=200, epoch_duration=30):
    sw_epoch_ratio = 0.0

    sw = sw_detect(Epoch_EEG, sf=200, freq_sw=(0.3, 1.5), dur_neg=(0.3, 1.5), dur_pos=(0.1, 1), amp_neg=(5, 200),
                   amp_pos=(10, 200), amp_ptp=(20, 200))

    # 如果有慢波检测结果
    if sw is not None:
        sw_mask1 = sw.get_mask()
        sw_highlight = Epoch_EEG * sw_mask1
        sw_highlight[sw_highlight == 0] = np.nan

        # 获取慢波检测结果，计算每个 epoch 中慢波的占比
        res = np.array([a_ for a_ in sw_highlight if not math.isnan(a_)])
        sw_epoch_ratio = len(res) / (sample_rate * epoch_duration)

    return sw_epoch_ratio

#mexihat(-10,10,15)用小波函数做卷积
def mexihat(LB,UB,N):
    out2 = np.linspace(LB, UB, N)
    out2 = out2 ** 2
    out1 = (2 / (np.sqrt(3) * math.pi ** 0.25)) * np.exp(-out2 / 2) * (1 - out2)
    return out1


#去趋势
def DFA(Epoch):
    N = len(Epoch)
    e = np.ones((N,1))
    e2 = -2 * e
    e2[0]=-1;e2[-1]=-1
    oper = sparse.spdiags(np.hstack((e,e2,e)).T, [-1, 0, 1], N, N)
    #此处oper值尚未验证，可能有微小区别
    opedoub = oper.T * oper
    alpha = 1e-5
    time_start = time.time()
    a = (2 / alpha * opedoub + np.eye(N)).I
    time_end = time.time()
    print('totally cost', time_end - time_start)
    b = Epoch.T
    uout = np.matmul( a , b)
    signal_Clean = Epoch.T - uout
    return signal_Clean


def EOG_EMG_processing(Epoch_raw):

    '''EMG信号提取'''
    #designfilt('bandpassiir','FilterOrder',4, ...'HalfPowerFrequency1',25,'HalfPowerFrequency2',80, ...'SampleRate',200)
    b, a = signal.butter(4, [0.25,0.8], btype='bandpass')
    Epoch_EMG = signal.filtfilt(b, a, Epoch_raw)
    t = np.linspace(-math.pi, math.pi, 100)
    # print('Epoch_EMG: ',Epoch_EMG)

    #time_start = time.time()
    wavemodel = mexihat(-10,10,15)
    spectra = abs(np.convolve(Epoch_EMG, wavemodel, mode='same'))**2
    spectra = (spectra - min(spectra))/(max(spectra)-min(spectra))
    #time_end = time.time()
    #print('totally cost', time_end - time_start)


    '''提取脉冲信号'''
    #阈值设定
    index_bool =  spectra > 0.3
    index = [int(i) for i in index_bool]#bool转为01值
    index_forward = np.append(index[2:] , [0,0])
    index_backward = np.append([0,0] , index[:-2])
    new_index = index + index_forward + index_backward
    new_index_bool = new_index>=1
    new_index = [int(i) for i in new_index_bool]#bool转为01值

    impulse_signal = Epoch_EMG*new_index
    newimf = np.empty((2,len(Epoch_EMG)))
    newimf[0,:] = impulse_signal
    newimf[1,:] = Epoch_EMG


    # plt.figure(num=0, figsize=(12, 6))
    # plt.subplot(211)
    # pd.Series(newimf[0,:]).plot()
    # plt.subplot(212)
    # pd.Series(newimf[1,:]).plot()

    ICNo=2  # the specified number of independent components
    PCNo=2  # the preserved number of PCs


    Z = np.empty((2,len(Epoch_EMG)))
    Z[0:] = newimf[0,:]
    Z[1,:] = newimf[1,:] - newimf[0,:]

    # plt.figure(num=1, figsize=(12, 6))
    # plt.subplot(211)
    # pd.Series(Z[0,:]).plot()
    # plt.subplot(212)
    # pd.Series(Z[1,:]).plot(color = ['tab:blue'])#不加color莫名其妙变橘色


    #EMG_all(6000*(i-1)+1:6000*i) = EMG
    EMG = np.mean(abs(newimf[1,:])) / np.mean(abs(Z[1,:])) * Z[1,:]
    # plt.figure(num=2, figsize=(12, 6))
    # pd.Series(EMG).plot()

    # bpFilt_EEG_1 = designfilt('bandpassiir','FilterOrder',2, ...
    #'HalfPowerFrequency1',0.5,'HalfPowerFrequency2',45, ...
    #'SampleRate',200)

    # time_start = time.time()
    signal_Clean = DFA(Epoch_raw)
    signal_Clean = signal_Clean.A
    signal_Clean = np.squeeze(signal_Clean)
    # time_end = time.time()
    # print('totally cost', time_end - time_start)
    # plt.figure(num=4, figsize=(12, 6))
    # pd.Series(signal_Clean).plot()
    # plt.show()
    # time_start = time.time()
    ratio = sw_detection2(3*signal_Clean)
    # time_end = time.time()
    # print('totally cost', time_end - time_start)

    d, c = signal.butter(2, 0.45, btype='lowpass')
    Epoch_EEG = signal.filtfilt(d, c, Epoch_raw)
    signal_Clean = DFA(Epoch_EEG)
    signal_Clean = signal_Clean.A
    signal_Clean = np.squeeze(signal_Clean)

    if ratio > 0.4:
        # d, c = signal.butter(2, 0.45, btype='lowpass')
        # Epoch_EEG = signal.filtfilt(d, c, Epoch_raw)
        # signal_Clean = DFA(Epoch_EEG)
        # signal_Clean = signal_Clean.A
        # signal_Clean = np.squeeze(signal_Clean)
        #time_start = time.time()
        imf = sift.sift(signal_Clean, max_imfs=5)
        #time_end = time.time()
        #print('totally cost', time_end - time_start)
        # plt.figure(num=5, figsize=(12, 18))
        # plt.subplot(511);pd.Series(imf[:, 0]).plot()
        # plt.subplot(512);pd.Series(imf[:, 1]).plot()
        # plt.subplot(513);pd.Series(imf[:, 2]).plot()
        # plt.subplot(514);pd.Series(imf[:, 3]).plot()
        # plt.subplot(515);pd.Series(imf[:, 4]).plot()
        # plt.show()
        temp = np.sum(imf[:, 2:5], axis=1)
        EEG = temp
        EOG = imf[:, 0]
    else:
        #f, e = signal.butter(2, [2*0.1/200, 2*45/200], btype='band')
        #Epoch_EEG = signal.filtfilt(f, e, Epoch_raw)
        #plt.figure(num=3, figsize=(12, 6))
        #pd.Series(Epoch_EEG).plot()
        #signal_Clean = DFA(Epoch_EEG)
        # plt.figure(num=4, figsize=(12, 6))
        # pd.Series(signal_Clean).plot()
        #time_start = time.time()
        imf = sift.sift(signal_Clean, max_imfs=5)
        #time_end = time.time()
        #print('totally cost', time_end - time_start)
        EEG = np.sum(imf[:, 0:3], axis=1)
        # plt.figure(num=6, figsize=(12, 6))
        # pd.Series(EEG).plot()
        Epoch_EEG = signal.filtfilt(d, c, Epoch_raw)
        imf = sift.sift(Epoch_EEG, max_imfs=5)
        EOG = np.sum(imf[:,1:5],axis=1)


    new_data = np.vstack((EEG, EOG, EMG))

    print(new_data.shape)

    return new_data


def get_epochs_data(data, epoch_len=6000):

    """
    获取 30s 一段的 sleep epochs
    """

    data_Epochs = []
    for i in range(0, len(data), epoch_len):
        epoch = data[i:i+epoch_len]
        if len(epoch) == epoch_len: 
            data_Epochs.append(epoch)

    return np.array(data_Epochs)

def load_dataset(subject_files):
    
    signals = []
    labels = []
    for sf in subject_files:
        data = np.load(sf, allow_pickle=True)
        x = data['EEG'].T.squeeze()
        y = np.array(data['label'])
        x = get_epochs_data(x)

        signals.append(x)
        labels.append(y)

    data_Epochs, label_Epochs = np.concatenate(signals), np.concatenate(labels)

    return data_Epochs, label_Epochs


def process_main():

    subject_files = glob.glob('./**npz')
    print(subject_files)

    #time_start = time.time()
    EEG_raw, label = load_dataset(subject_files)
    #time_end = time.time()
    #print('totally cost', time_end - time_start)

    [len, tim] = shape(EEG_raw)
    EEG_all = np.zeros((len*tim))
    EOG_all = np.zeros((len*tim))
    EMG_all = np.zeros((len*tim))
    for e in range(0, len): # EEG_raw.shape[0]): # num of epochs, 跑一个数据太耗时，先测试 1个 epoch
        # time_start = time.time()
        mult_chan_data = EOG_EMG_processing(EEG_raw[e])
        # time_end = time.time()
        # print('totally cost', time_end - time_start)
        print(e)
        EEG_all[6000*e:6000*(e+1)] = mult_chan_data[0]
        EOG_all[6000*e:6000*(e+1)] = mult_chan_data[1]
        EMG_all[6000*e:6000*(e+1)] = mult_chan_data[2]

    np.savez('newdata.npz',EEG_all, EOG_all, EMG_all)

        # TODO: 多通道数据保存为新的 npz 文件
    # plt.figure(num=5, figsize=(12, 18))
    # plt.subplot(511);pd.Series(imf[:, 0]).plot()
    # plt.subplot(512);pd.Series(imf[:, 1]).plot()
    # plt.subplot(513);pd.Series(imf[:, 2]).plot()
    # plt.subplot(514);pd.Series(imf[:, 3]).plot()
    # plt.subplot(515);pd.Series(imf[:, 4]).plot()
    # plt.show()


    
if __name__ == '__main__':

    process_main()
    
    # #导入及类型维度转换 coding:UTF-8
    # matFile = "./2021122202.mat"
    # data = scio.loadmat(matFile)
    # data1=data['data1'][0]
    # data2=data['data2'][0]
    # time1=data['time1'][0]
    # time2=data['time2'][0]
    # timeArray=data['timeArray'][0]

    # stageArray=data['stageArray']
    # #30x200=6000,array元素对应采样点，Array对应epoch
    # stagearray = np.matmul(np.ones((6000,1)) , stageArray)
    # stagearray = stagearray.ravel()
    # stageArray=data['stageArray'][0]


    # #超参挑epoch
    # fs = 200
    # N = 499
    # M = N + 1

    # #分期数字换文字创建 stage
    # mapping = {
    #     0 : "N3",
    #     1 : "N2",
    #     2 : "N1",
    #     3 : "REM",
    #     4 : "WK",
    #     5 : "Nope"
    #     }
    # stage=[]
    # for i in range(len(stageArray)):
    #     stage.append(1)
    #     stage[i] = mapping[stageArray[i]]


    # #寻找时间戳匹配点生成epoch
    # index1 = np.where(time2==timeArray[N])
    # index2 = np.where(time2==timeArray[M])
    # Epoch_raw = data2[index1[0][0]:index2[0][0]]

    # EOG_EMG_processing(Epoch_raw)
