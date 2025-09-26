import numpy as np

# 加载.npy文件中的数组
data1 = np.load(r'E:\dataapp\布料识别\算法2\test_data_q8x.npy')
data2 = np.load(r'E:\dataapp\布料识别\算法2\test_data_w8x.npy')
print(data1.shape)
print(data2.shape)
# N=5
# data3=data1[N:]
# print(data3.shape)
# # 拼接数组
combined_data = np.concatenate((data1, data2), axis=2)
print(combined_data.shape)
np.save('test_h8x.npy',combined_data)
