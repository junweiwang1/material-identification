import numpy as np
import seaborn as sns
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix
from torch import nn, optim
from torch.nn import init
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset, DataLoader

from buliao2.model import Mymodel


# 定义自定义数据集类
class CustomDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        input_data = self.x[index].numpy()  # 将张量转换为 NumPy 数组
        target = self.y[index].numpy()      # 将张量转换为 NumPy 数组
        input_data = torch.from_numpy(input_data).float()
        target = torch.tensor(target)#,dtype=torch.long

        return input_data, target


EMGTRAIN = torch.from_numpy(np.load(r'E:\dataapp\buliao2\train_5500x.npy'))
EMGTEST = torch.from_numpy(np.load(r'E:\dataapp\buliao2\test_5500x.npy'))
LABELTRAIN = torch.from_numpy(np.load(r'E:\dataapp\buliao2\train_5500y.npy'))
LABELTEST = torch.from_numpy(np.load(r'E:\dataapp\buliao2\test_5500y.npy'))


traindatasets=CustomDataset(EMGTRAIN.float(),LABELTRAIN.long())
testdatasets=CustomDataset(EMGTEST.float(),LABELTEST.long())


# 创建 DataLoader 来加载数据
batch_size = 64#128，83%
train_loader = DataLoader(traindatasets, batch_size=batch_size, shuffle=True)#shuffle=True表示打乱训练集
test_loader = DataLoader(testdatasets, batch_size=batch_size, shuffle=False)
#print(type(train_loader))
#print(test_loader.shape)

# 遍历数据加载器，查看每个批次的形状
for batch in train_loader:
    input_data, target = batch
    print("Input data shape:", input_data.shape)#torch.Size([64, 500, 1])
    print("Target shape:", target.shape)#torch.Size([64])
    print(type(input_data))#torch.Tensor
    break  # 仅打印第一个批次以防止输出过多



model=Mymodel()
if torch.cuda.is_available():
    model = model.cuda()


# 损失函数
loss_fn = nn.CrossEntropyLoss()
clip_value = 1.0
if torch.cuda.is_available():
    loss_fn = loss_fn.cuda()
# 优化器
learning_rate = 0.1
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

scheduler = StepLR(optimizer, step_size=5, gamma=0.5)
# 设置训练网络的一些参数
# 记录训练的次数
total_train_step = 0
# 记录测试的次数
total_test_step = 0
# 训练的轮数
epoch = 100
train_accs = []
test_accs = []
loss_quanji = np.zeros(epoch)
loss_quanji1 = np.zeros(epoch)
# 训练模型
for i in range(epoch):
    print("-------第 {} 轮训练开始-------".format(i+1))

    # 训练步骤开始
    model.train()
    total = 0
    correct = 0

    running_loss = 0.0
    running_loss1 = 0.0
    for data in train_loader:
        input_data, targets = data
        if torch.cuda.is_available():
            input_data = input_data.cuda()
            targets = targets.cuda()
        input_data = input_data.permute(0, 2, 1)
        outputs = model(input_data)
        loss = loss_fn(outputs, targets)

        _, predicted = torch.max(outputs, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()
        running_loss += loss.item()

        # 优化器优化模型
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
        optimizer.step()
        if i < len(loss_quanji):
            loss_quanji[i] = loss.item()
        else:
            print(f"错误：索引 {i} 超出了 loss_quanji 的有效范围，大小为 {len(loss_quanji)}")

        total_train_step = total_train_step + 1
    print("第%d轮的学习率：%f" % (i + 1, optimizer.param_groups[0]['lr']))

    scheduler.step()
    print(' Loss {}'.format( running_loss / len(train_loader)))

    train_acc = (correct / total) * 100


    print('Train accuracy: {:.2f}'.format(train_acc))

    #侧式步骤开始

    model.eval()
    total1=0
    total_test_loss=0
    total_accuracy=0
    correct1=0
    all_true = []
    all_pred = []
    with torch.no_grad():
        for data in test_loader:
            input_data,targets=data
            if torch.cuda.is_available():
                input_data = input_data.cuda()
                targets = targets.cuda()
            input_data = input_data.permute(0, 2, 1)
            all_true.extend(targets.tolist())
            outputs=model(input_data)
            loss1=loss_fn(outputs,targets)
            _, predicted = torch.max(outputs, 1)
            all_pred.extend(predicted.tolist())
            total1 += targets.size(0)
            total_test_loss=total_test_loss+loss1.item()
            correct1 += (predicted == targets).sum().item()
    test_acc = (correct1 / total1) * 100

    best_accuracy = 0.0
    best_model_params = None

    # 在每个epoch结束后更新最高准确率和保存最佳模型参数
    # if test_acc > best_accuracy:
    #     best_accuracy = test_acc
    #     best_model_params = model.state_dict()
    #     # 保存最佳模型的参数
    #     torch.save(best_model_params, 'best_model_params1.pth')
    #     torch.save(model, 'best_model1.pth')  # 保存整个模型

    train_accs.append(train_acc)
    test_accs.append(test_acc)
    #loss_quanji1[epoch] = loss1.item()
    if i < len(loss_quanji1):
        loss_quanji1[i] = loss1.item()
    else:
        print(f"错误：索引 {i} 超出了 loss_quanji 的有效范围，大小为 {len(loss_quanji)}")

    print( "整体测试集上的Loss：{}".format(total_test_loss))
    print("整体测试集上的正确率：{}".format(test_acc))
#     plt.figure(1)
#     plt.plot(loss_quanji, label="$train$", color="blue", linewidth=2)
#     plt.plot(loss_quanji1, label="$test$", color="red", linewidth=2)
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.legend()
#     plt.savefig('loss2.png')
#     plt.close()
#
#     plt.plot(train_accs, label='Training Accuracy', color="blue", linewidth=2)
#     plt.plot(test_accs, label='Testing Accuracy', color="red", linewidth=2)
# # 添加图表标题和标签
#     plt.title('Training and Testing Accuracy')
#     plt.xlabel('Epoch')
#     plt.ylabel('Accuracy')
#     plt.legend()
#     plt.savefig('acc2.png')
#     plt.close()
    # 混淆矩阵的热力图
    if test_acc > best_accuracy:

        best_accuracy = test_acc
        best_model_params = model.state_dict()
        torch.save(best_model_params, 'best_model_params2.pth')
        torch.save(model, 'best_model2.pth')  # 保存整个模型

        xtick = ['1', '2', '3', '4', '5','6','7','8','9']

        ytick = ['1', '2', '3', '4', '5','6','7','8','9']
        c1 = confusion_matrix(all_true, all_pred)

        class_counts = np.sum(c1, axis=1)  # 每个类别的样本总数
        percentages = np.round(c1 / class_counts[:, np.newaxis] * 100, decimals=1)  # 计算百分比

        # # 计算小方块百分比
        percentages = c1.astype('float') / c1.sum(axis=1)[:, np.newaxis]
        percentages *= 100
        percentages = np.round(percentages, decimals=1)

        fig, ax = plt.subplots(figsize=(16, 16))  # 设置画布大小
        sns.set(font_scale=2)  # 设置字体大小
        ax = sns.heatmap(percentages, fmt='', cmap='Blues', annot=False, cbar=True, xticklabels=xtick,
                         yticklabels=ytick,
                         square=True, vmin=0, vmax=100,cbar_kws={"shrink": 0.8})
        plt.tight_layout()
    #
        for i in range(len(c1)):
            for j in range(len(c1[i])):
                if percentages[i][j] > 60:
                    text_color = 'white'
                else:
                    text_color = 'black'
                text = f'{percentages[i][j]}%\n'
                ax.text(j + 0.5, i + 0.5, text, ha='center', va='center', fontsize=16, fontweight='bold',
                        fontfamily='Calibri', color=text_color)
    #

        plt.title('Confusion Matrix', fontsize=25, fontweight='bold', fontfamily='Calibri')
        plt.xticks(rotation=0, fontsize=18, fontweight='bold', fontfamily='Calibri')
        plt.yticks(fontsize=18, fontweight='bold', fontfamily='Calibri')
        plt.ylabel('True Label', fontsize=25, fontweight='bold', fontfamily='Calibri')
        plt.xlabel('Predicted Label', fontsize=25, fontweight='bold', fontfamily='Calibri')
        # 保存混淆矩阵热力图
        plt.savefig('best_confusion_matrix.png')



    # plt.savefig('confusion_matrix_{}.png'.format(i+1))


    plt.show(block=False)
    plt.pause(1)
    plt.close()
    # 保存模型
    #torch.save(model, 'model_{}.pth'.format(i+1))

    # 保存模型参数
    #torch.save(model.state_dict(), 'model_params_{}.pth'.format(i+1))


