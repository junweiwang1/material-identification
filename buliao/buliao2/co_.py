import numpy as np

# 假设有三个.npy文件 file1.npy, file2.npy, file3.npy
# 加载.npy文件
data1 = np.load(r'E:\dataapp\布料识别\算法2\n\test_h0x.npy')
data2 = np.load(r'E:\dataapp\布料识别\算法2\n\test_h1x.npy')
data3 = np.load(r'E:\dataapp\布料识别\算法2\n\test_h2x.npy')
data4 = np.load(r'E:\dataapp\布料识别\算法2\n\test_h3x.npy')
data5 = np.load(r'E:\dataapp\布料识别\算法2\n\test_h4x.npy')
data6 = np.load(r'E:\dataapp\布料识别\算法2\n\test_h5x.npy')
data7 = np.load(r'E:\dataapp\布料识别\算法2\n\test_h6x.npy')
data8 = np.load(r'E:\dataapp\布料识别\算法2\n\test_h7x.npy')
data9 = np.load(r'E:\dataapp\布料识别\算法2\n\test_h8x.npy')
print(data1.shape)
print(data2.shape)
print(data3.shape)
print(data4.shape)
print(data5.shape)
print(data6.shape)
print(data7.shape)
print(data8.shape)
print(data9.shape)

# 合并数据
combined_data = np.concatenate((data1, data2, data3,data4,data5,data6,data7,data8,data9), axis=0)
print(combined_data.shape)
# 保存为新的.npy文件
np.save('test_5500x.npy', combined_data)
