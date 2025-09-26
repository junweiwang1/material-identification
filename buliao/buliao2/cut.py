import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os

# 定义Excel文件所在的目录
dir_path = r'E:\dataapp\布料识别\纹理识别\8'
# dir_path = 'D:/下载/微信文件/WeChat Files/wxid_z1zyi2liokyd22/FileStorage/File/2023-05/data1'


# 定义滑动窗口大小和步长
window_size =5500
step = 250

# 定义数据和标签的列表
train_data = []
train_label = []
test_data = []
test_label = []

# 遍历目录下的所有Excel文件

for filename in os.listdir(dir_path):
    if filename.endswith('.xlsx'):
        # 读取数据和标签
        data_df = pd.read_excel(os.path.join(dir_path, filename), sheet_name='Data', header=None)
        label_df = pd.read_excel(os.path.join(dir_path, filename), sheet_name='label', header=None)

        # 将数据和标签转换成numpy数组
        data = data_df.to_numpy()
        label = label_df.to_numpy()

        # 将数据和标签切割成小块并转换成三维张量
        data_slices = []
        label_slices = []
        for i in range(0, len(data) - window_size + 1, step):
            data_slice = data[i:i + window_size]
            #label_slice = label[i + window_size - 1]
            if i + window_size - 1 < len(label):
                label_slice = label[i + window_size - 1]
                # 处理 label_slice
            else:
                # 越界处理，例如打印一条警告消息或执行其他适当的操作
                print("Index out of bounds. Skipping this iteration.")

            # fig, ax = plt.subplots(figsize=(10, 8))
            # ax.plot(data_slice)
            # ax.set_xlabel('Time (s)')
            # ax.set_ylabel('Amplitude (mV)')
            # ax.set_title('Texture signal')
            # ax.legend()
            # plt.show()

            data_slices.append(data_slice)
            label_slices.append(label_slice)


        data_slices = np.array(data_slices)
        label_slices = np.array(label_slices)
        label_slices = label_slices.squeeze()
        # 划分训练集和测试集并保存到列表中
        if len(data_slices) > 0:
            train_data_slices, test_data_slices, train_label_slices, test_label_slices = train_test_split(
                data_slices, label_slices, test_size=0.2, random_state=42)
            train_data.append(train_data_slices)
            train_label.append(train_label_slices)
            test_data.append(test_data_slices)
            test_label.append(test_label_slices)





# 合并训练集和测试集
train_data = np.concatenate(train_data, axis=0)
test_data = np.concatenate(test_data, axis=0)
train_label = np.concatenate(train_label)
test_label = np.concatenate(test_label)

# 对测试集和验证集归一化
max_value = np.max(abs(data))
# print(max_value)
min_value = np.min(abs(data))
# print(min_value)
train_data = (train_data - min_value) / (max_value - min_value)
test_data = (test_data - min_value) / (max_value - min_value)

# 打乱标签
# nb_samples = len(train_label)
# id_list = np.arange(nb_samples)
# np.random.shuffle(id_list)
# train_data = train_data[id_list]
# train_label = train_label[id_list]
#
#
# nb_samples = len(test_label)
# id_list = np.arange(nb_samples)
# np.random.shuffle(id_list)
# test_data = test_data[id_list]
# test_label = test_label[id_list]

print(train_data.shape)
print(train_label.shape)
print(test_data.shape)
print(test_label.shape)

# 保存训练集和测试集的数据和标签
np.save('train_data_w8x.npy', train_data)#(11929, 1500, 1)2x
# np.save('train_label_20.npy', train_label)
np.save('test_data_w8x.npy', test_data)
# np.save('test_label_20.npy', test_label)
np.save('train_w8y.npy',train_label)
np.save('test_w8y.npy',test_label)


