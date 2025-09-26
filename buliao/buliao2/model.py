import torch
from torch import nn
from torch.nn import init


class SEAttention(nn.Module):

    def __init__(self, channel,reduction):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel// reduction, channel, bias=False),
            nn.Sigmoid()
        )


    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_in')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
       # print(x.size)
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
class  Mymodel(nn.Module):
    def __init__(self):
        super(Mymodel,self).__init__()#1,500
        self.conv0=nn.Conv1d(3,8,3,padding=1)
        self.bn0=torch.nn.BatchNorm1d(8)
        self.relu0 = nn.ReLU()
        self.pool0 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv1 = nn.Conv1d(8, 32, kernel_size=3, padding=1)
        self.bn1 = torch.nn.BatchNorm1d(32)

        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = torch.nn.BatchNorm1d(64)

        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = torch.nn.BatchNorm1d(128)
        self.SE3 = SEAttention(channel=128, reduction=16)

        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv4 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn4 = torch.nn.BatchNorm1d(256)
        self.SE4 = SEAttention(channel=256, reduction=16)

        self.relu4 = nn.ReLU()
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv5 = nn.Conv1d(256, 512, kernel_size=3, padding=2)
        self.bn5 = torch.nn.BatchNorm1d(512)
        self.SE5 = SEAttention(channel=512, reduction=16)

        self.relu5 = nn.ReLU()
        self.pool5 = nn.MaxPool1d(kernel_size=2, stride=2)



        self.dropout = nn.Dropout(p=0.5)

        # Fully connected layers
        self.flatten=nn.Flatten()
        self.fc1 = nn.Linear(44032, 128)
        self.relu6 = nn.ReLU()
        self.fc2 = nn.Linear(128, 9)
    def forward(self,x):
        #x = x.permute(0, 2, 1)
        #x = x.to(self.conv1.weight.device)
        x=self.conv0(x)
        x=self.bn0(x)
        x=self.relu0(x)
        x=self.pool0(x)

        x=self.conv1(x)
        x=self.bn1(x)
        #x = x.unsqueeze(1).transpose(1, 2)
        #x=self.SE1(x)
        #x = torch.squeeze(x)
        x=self.relu1 (x)
        x=self.pool1(x)

        x=self.conv2(x)
        x=self.bn2(x)
        #x = x.unsqueeze(1).transpose(1, 2)
        #x = self.SE2(x)
        #x = torch.squeeze(x)
        x=self.relu2(x)
        x=self.pool2 (x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = x.unsqueeze(1).transpose(1, 2)
        x = self.SE3(x)
        x = torch.squeeze(x)
        x = self.relu3(x)
        x = self.pool3(x)

        x = self.conv4(x)
        x = self.bn4(x)
        x = x.unsqueeze(1).transpose(1, 2)
        x = self.SE4(x)
        x = torch.squeeze(x)
        x = self.relu4(x)
        x = self.pool4(x)

        x = self.conv5(x)
        x = self.bn5(x)
        x = x.unsqueeze(1).transpose(1, 2)
        x = self.SE5(x)
        x = torch.squeeze(x)
        x = self.relu5(x)
        x = self.pool5(x)

        x=self.dropout(x)
        x=self.flatten(x)
        x=self.fc1(x)
        x=self.relu6(x)
        x=self.fc2(x)

        return x