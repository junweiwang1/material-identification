import numpy as np

# 假设有三个.npy文件 file1.npy, file2.npy, file3.npy
# 加载.npy文件
data1 = np.load(r'E:\dataapp\食管道\test_200x.npy')
data2 = np.load(r'E:\dataapp\食管道\test_200y.npy')
data3 = np.load(r'E:\dataapp\食管道\train_200x.npy')
data4=np.load(r'E:\dataapp\食管道\train_200y.npy')
print(data1.shape)
print(data2.shape)
print(data3.shape)
print(data4.shape)